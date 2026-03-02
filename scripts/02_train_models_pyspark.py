
import os
import time
from typing import Tuple

from pyspark.sql import SparkSession
from pyspark.storagelevel import StorageLevel

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression,
    LinearSVC,
    RandomForestClassifier,
    GBTClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


PARQUET_PATH = "data/parquet/susy"
MODEL_DIR = "models"
METRICS_OUT = "data/tableau/model_metrics.csv"

FEATURE_COLS = [f"f{i}" for i in range(1, 19)]
LABEL_COL = "label"


def make_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("SUSY_Train_Models_2Phase")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def eval_binary(pred_df, label_col="label", pred_col="prediction", raw_col="rawPrediction") -> Tuple[float, float, float]:
    """Return (F1, Accuracy, ROC-AUC)."""
    f1_eval = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="f1")
    acc_eval = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol=pred_col, metricName="accuracy")
    auc_eval = BinaryClassificationEvaluator(labelCol=label_col, rawPredictionCol=raw_col, metricName="areaUnderROC")
    return float(f1_eval.evaluate(pred_df)), float(acc_eval.evaluate(pred_df)), float(auc_eval.evaluate(pred_df))


def cv_best_stage(estimator, grid, train_df, assembler, scaler, parallelism=2):
    """
    Run CV on smaller dataset to pick best hyperparameters.
    Returns: (best_estimator_stage, tuning_time_sec)
    """
    pipeline = Pipeline(stages=[assembler, scaler, estimator])

    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=grid,
        evaluator=BinaryClassificationEvaluator(
            labelCol=LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        ),
        numFolds=3,
        parallelism=parallelism,
        seed=42,
    )

    t0 = time.time()
    cv_model = cv.fit(train_df)
    tune_sec = time.time() - t0

    best_pipeline = cv_model.bestModel
    best_stage = best_pipeline.stages[-1] 
    return best_stage, tune_sec


def fit_final(estimator, train_df, test_df, assembler, scaler):
    """Fit final pipeline (no CV) and evaluate on test."""
    pipeline = Pipeline(stages=[assembler, scaler, estimator])
    t0 = time.time()
    model = pipeline.fit(train_df)
    train_sec = time.time() - t0

    pred = model.transform(test_df)
    f1, acc, auc = eval_binary(pred, label_col=LABEL_COL)
    return model, f1, acc, auc, train_sec


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("data/tableau", exist_ok=True)

    spark = make_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.parquet(PARQUET_PATH).select([LABEL_COL] + FEATURE_COLS)


    train, test = df.randomSplit([0.8, 0.2], seed=42)
    train = train.persist(StorageLevel.MEMORY_AND_DISK)
    test = test.persist(StorageLevel.MEMORY_AND_DISK)

  
    train_tune = train.sample(False, 0.10, seed=42).persist(StorageLevel.MEMORY_AND_DISK)

  
    train_tree = train.sampleBy(LABEL_COL, fractions={0.0: 0.25, 1.0: 0.25}, seed=42).persist(StorageLevel.MEMORY_AND_DISK)
    train_tree_tune = train_tree.sample(False, 0.30, seed=42).persist(StorageLevel.MEMORY_AND_DISK)

    print("Train rows:", train.count())
    print("Tune rows:", train_tune.count())
    print("Train_tree rows:", train_tree.count())
    print("Tree_tune rows:", train_tree_tune.count())
    print("Test rows:", test.count())


    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

    results = []

    lr = LogisticRegression(labelCol=LABEL_COL, featuresCol="features", maxIter=30)
    lr_grid = (ParamGridBuilder()
               .addGrid(lr.regParam, [0.0, 0.01])
               .addGrid(lr.elasticNetParam, [0.0, 0.5])
               .build())

    best_lr_stage, tune_sec = cv_best_stage(lr, lr_grid, train_tune, assembler, scaler, parallelism=2)
    best_lr_reg = best_lr_stage.getOrDefault("regParam")
    best_lr_en = best_lr_stage.getOrDefault("elasticNetParam")
    print(f"[LogReg] tuning done (sec={tune_sec:.1f}). Best regParam={best_lr_reg} elasticNet={best_lr_en}")

    final_lr = LogisticRegression(
        labelCol=LABEL_COL, featuresCol="features", maxIter=50,
        regParam=best_lr_reg,
        elasticNetParam=best_lr_en
    )

    lr_model, f1, acc, auc, train_sec = fit_final(final_lr, train, test, assembler, scaler)
    out_path = os.path.join(MODEL_DIR, "LogReg")
    lr_model.write().overwrite().save(out_path)
    print(f"[LogReg] saved -> {out_path}")
    print(f"[LogReg] F1={f1:.4f} Acc={acc:.4f} AUC={auc:.4f} TrainSec={train_sec:.1f}")
    results.append(("LogReg", f1, acc, auc, train_sec))

  
    lsvc = LinearSVC(labelCol=LABEL_COL, featuresCol="features", maxIter=30)
    lsvc_grid = (ParamGridBuilder()
                 .addGrid(lsvc.regParam, [0.01, 0.1])
                 .build())

    best_svc_stage, tune_sec = cv_best_stage(lsvc, lsvc_grid, train_tune, assembler, scaler, parallelism=2)
    best_svc_reg = best_svc_stage.getOrDefault("regParam")
    print(f"[LinearSVC] tuning done (sec={tune_sec:.1f}). Best regParam={best_svc_reg}")

    final_svc = LinearSVC(
        labelCol=LABEL_COL, featuresCol="features", maxIter=50,
        regParam=best_svc_reg
    )

    svc_model, f1, acc, auc, train_sec = fit_final(final_svc, train, test, assembler, scaler)
    out_path = os.path.join(MODEL_DIR, "LinearSVC")
    svc_model.write().overwrite().save(out_path)
    print(f"[LinearSVC] saved -> {out_path}")
    print(f"[LinearSVC] F1={f1:.4f} Acc={acc:.4f} AUC={auc:.4f} TrainSec={train_sec:.1f}")
    results.append(("LinearSVC", f1, acc, auc, train_sec))

    
    rf = RandomForestClassifier(labelCol=LABEL_COL, featuresCol="features", seed=42)
    rf_grid = (ParamGridBuilder()
               .addGrid(rf.numTrees, [50, 80])
               .addGrid(rf.maxDepth, [5, 8])
               .build())

    best_rf_stage, tune_sec = cv_best_stage(rf, rf_grid, train_tree_tune, assembler, scaler, parallelism=2)
    best_rf_trees = best_rf_stage.getOrDefault("numTrees")
    best_rf_depth = best_rf_stage.getOrDefault("maxDepth")
    print(f"[RandomForest] tuning done (sec={tune_sec:.1f}). Best trees={best_rf_trees} depth={best_rf_depth}")

    final_rf = RandomForestClassifier(
        labelCol=LABEL_COL, featuresCol="features", seed=42,
        numTrees=best_rf_trees,
        maxDepth=best_rf_depth
    )

    rf_model, f1, acc, auc, train_sec = fit_final(final_rf, train_tree, test, assembler, scaler)
    out_path = os.path.join(MODEL_DIR, "RandomForest")
    rf_model.write().overwrite().save(out_path)
    print(f"[RandomForest] saved -> {out_path}")
    print(f"[RandomForest] F1={f1:.4f} Acc={acc:.4f} AUC={auc:.4f} TrainSec={train_sec:.1f}")
    results.append(("RandomForest", f1, acc, auc, train_sec))

  
    gbt = GBTClassifier(labelCol=LABEL_COL, featuresCol="features", seed=42, maxIter=20)
    gbt_grid = (ParamGridBuilder()
                .addGrid(gbt.maxDepth, [3, 5])
                .addGrid(gbt.stepSize, [0.1])
                .build())

    best_gbt_stage, tune_sec = cv_best_stage(gbt, gbt_grid, train_tree_tune, assembler, scaler, parallelism=2)
    best_gbt_depth = best_gbt_stage.getOrDefault("maxDepth")
    best_gbt_step = best_gbt_stage.getOrDefault("stepSize")
    print(f"[GBT] tuning done (sec={tune_sec:.1f}). Best depth={best_gbt_depth} stepSize={best_gbt_step}")

    final_gbt = GBTClassifier(
        labelCol=LABEL_COL, featuresCol="features", seed=42,
        maxIter=30,
        maxDepth=best_gbt_depth,
        stepSize=best_gbt_step
    )

    gbt_model, f1, acc, auc, train_sec = fit_final(final_gbt, train_tree, test, assembler, scaler)
    out_path = os.path.join(MODEL_DIR, "GBT")
    gbt_model.write().overwrite().save(out_path)
    print(f"[GBT] saved -> {out_path}")
    print(f"[GBT] F1={f1:.4f} Acc={acc:.4f} AUC={auc:.4f} TrainSec={train_sec:.1f}")
    results.append(("GBT", f1, acc, auc, train_sec))


    with open(METRICS_OUT, "w") as f:
        f.write("model,f1,accuracy,auc,train_time_sec\n")
        for (name, f1, acc, auc, tsec) in results:
            f.write(f"{name},{f1},{acc},{auc},{tsec}\n")

    print(f"\nWrote: {METRICS_OUT}")


    train.unpersist()
    test.unpersist()
    train_tune.unpersist()
    train_tree.unpersist()
    train_tree_tune.unpersist()

    spark.stop()


if __name__ == "__main__":
    main()