import os
import time
import csv

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, rand, floor, sum as Fsum, lit
from pyspark.sql.window import Window

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array


PARQUET_PATH = "data/parquet/susy"
MODEL_DIR = "models"
OUT_DIR = "data/tableau"

FEATURE_COLS = [f"f{i}" for i in range(1, 19)]
LABEL_COL = "label"


def make_spark():
    return (
        SparkSession.builder
        .appName("SUSY_Export_For_Tableau")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def eval_metrics(pred_df):
    f1_eval = MulticlassClassificationEvaluator(labelCol=LABEL_COL, predictionCol="prediction", metricName="f1")
    acc_eval = MulticlassClassificationEvaluator(labelCol=LABEL_COL, predictionCol="prediction", metricName="accuracy")
    auc_eval = BinaryClassificationEvaluator(labelCol=LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    return float(f1_eval.evaluate(pred_df)), float(acc_eval.evaluate(pred_df)), float(auc_eval.evaluate(pred_df))


def write_model_metrics(rows, out_path: str):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "f1", "accuracy", "auc", "score_time_sec"])
        for r in rows:
            w.writerow(r)


def export_confusion_matrix_long(pred_df, out_path: str):
    cm = (
        pred_df.select(
            col(LABEL_COL).cast("int").alias("actual"),
            col("prediction").cast("int").alias("predicted"),
        )
        .groupBy("actual", "predicted")
        .count()
    )

    pdf = cm.toPandas()
    existing = {(int(a), int(p)): int(c) for a, p, c in pdf[["actual", "predicted", "count"]].itertuples(index=False)}
    full = []
    for a in [0, 1]:
        for p in [0, 1]:
            full.append((a, p, existing.get((a, p), 0)))

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["actual", "predicted", "count"])
        w.writerows(full)


def export_predictions_sample(pred_df, out_path: str, n=200000, seed=42):
    prob1 = vector_to_array(col("probability"))[1].alias("prob_1")
    raw1 = vector_to_array(col("rawPrediction"))[1].alias("raw_1")

    sample = (
        pred_df.select(
            col(LABEL_COL).cast("int").alias("label"),
            col("prediction").cast("int").alias("prediction"),
            prob1,
            raw1,
            *[col(c) for c in FEATURE_COLS],
        )
        .orderBy(rand(seed))
        .limit(n)
    )

    sample.coalesce(1).write.mode("overwrite").option("header", "true").csv(out_path)


def export_roc_points_binned(pred_df, out_path: str, bins: int = 1000):
    """
    ROC curve via binned scores + cumulative sums (1 Spark job).
    Output columns: threshold,fpr,tpr
    """
    prob1 = vector_to_array(col("probability"))[1].alias("prob_1")

    base = pred_df.select(
        col(LABEL_COL).cast("int").alias("label"),
        prob1
    )

   
    binned = base.withColumn("bin", floor(col("prob_1") * lit(bins)).cast("int"))

  
    agg = (
        binned.groupBy("bin")
        .agg(
            Fsum((col("label") == 1).cast("int")).alias("pos"),
            Fsum((col("label") == 0).cast("int")).alias("neg"),
        )
    )

   
    totals = agg.agg(Fsum(col("pos")).alias("P"), Fsum(col("neg")).alias("N")).collect()[0]
    P = float(totals["P"])
    N = float(totals["N"])

    
    w = Window.orderBy(col("bin").desc()).rowsBetween(Window.unboundedPreceding, Window.currentRow)
    roc_df = (
        agg
        .withColumn("TP", Fsum(col("pos")).over(w))
        .withColumn("FP", Fsum(col("neg")).over(w))
        .withColumn("tpr", (col("TP") / lit(P)))
        .withColumn("fpr", (col("FP") / lit(N)))
        .withColumn("threshold", (col("bin") / lit(float(bins))))
        .select("threshold", "fpr", "tpr")
        .orderBy(col("threshold").asc())
    )

    roc_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(out_path)


def export_feature_importance(pipeline_model: PipelineModel, model_name: str, out_path: str):
    last_stage = pipeline_model.stages[-1]
    if not hasattr(last_stage, "featureImportances"):
        return

    importances = last_stage.featureImportances
    rows = [(model_name, f"f{idx+1}", float(imp)) for idx, imp in enumerate(importances)]

    write_header = not os.path.exists(out_path)
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["model", "feature", "importance"])
        w.writerows(rows)


def write_scaling_template(out_path: str):
    rows = [
        ("strong", 2, 1.00, "", "baseline run"),
        ("strong", 4, 1.00, "", "more cores"),
        ("strong", 8, 1.00, "", "more cores"),
        ("weak",   2, 0.25, "", "smaller data"),
        ("weak",   4, 0.50, "", "more data with more cores"),
        ("weak",   8, 1.00, "", "full data with more cores"),
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "cores_or_executors", "dataset_fraction", "runtime_sec", "notes"])
        for r in rows:
            w.writerow(r)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    spark = make_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.parquet(PARQUET_PATH).select([LABEL_COL] + FEATURE_COLS)
    _, test = df.randomSplit([0.8, 0.2], seed=42)

    model_names = ["LogReg", "LinearSVC", "RandomForest", "GBT"]

    metrics_rows = []
    feature_imp_path = os.path.join(OUT_DIR, "feature_importance.csv")
    if os.path.exists(feature_imp_path):
        os.remove(feature_imp_path)

    best_auc = -1.0
    best_name = None
    best_pred = None

    for name in model_names:
        model_path = os.path.join(MODEL_DIR, name)
        print(f"Loading model: {name} from {model_path}")

        pm = PipelineModel.load(model_path)

        t0 = time.time()
        pred = pm.transform(test)
        score_sec = time.time() - t0

        f1, acc, auc = eval_metrics(pred)
        metrics_rows.append((name, f1, acc, auc, score_sec))
        print(f"[{name}] F1={f1:.4f} Acc={acc:.4f} AUC={auc:.4f} ScoreSec={score_sec:.2f}")

        export_feature_importance(pm, name, feature_imp_path)

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pred = pred

   
    write_model_metrics(metrics_rows, os.path.join(OUT_DIR, "model_metrics.csv"))

    
    cm_path = os.path.join(OUT_DIR, "confusion_matrix_long.csv")
    export_confusion_matrix_long(best_pred, cm_path)

 
    roc_folder = os.path.join(OUT_DIR, "roc_curve_points_csv")
    export_roc_points_binned(best_pred, roc_folder, bins=1000)

 
    pred_sample_out = os.path.join(OUT_DIR, "predictions_sample_csv")
    export_predictions_sample(best_pred, pred_sample_out, n=200000, seed=42)

  
    scaling_path = os.path.join(OUT_DIR, "scaling_results.csv")
    write_scaling_template(scaling_path)

    print("\n=== EXPORT SUMMARY ===")
    print(f"Wrote: {os.path.join(OUT_DIR, 'model_metrics.csv')}")
    print(f"Wrote: {cm_path} (best model={best_name}, auc={best_auc:.4f})")
    print(f"Wrote ROC folder: {roc_folder} (use part-*.csv in Tableau)")
    print(f"Wrote sample folder: {pred_sample_out} (use part-*.csv in Tableau)")
    if os.path.exists(feature_imp_path):
        print(f"Wrote: {feature_imp_path}")
    print(f"Wrote: {scaling_path}")

    spark.stop()


if __name__ == "__main__":
    main()