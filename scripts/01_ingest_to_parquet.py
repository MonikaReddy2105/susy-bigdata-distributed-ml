import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, isnan, when, lit
from pyspark.storagelevel import StorageLevel

RAW_CSV = "data/raw/SUSY.csv"
OUT_PARQUET = "data/parquet/susy"
OUT_STATS = "data/parquet/ingestion_stats"  


COLS = ["label"] + [f"f{i}" for i in range(1, 19)]

def make_spark():
    return (
        SparkSession.builder
        .appName("SUSY_Ingestion_Parquet")
       
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.files.maxPartitionBytes", str(128 * 1024 * 1024))  
        .getOrCreate()
    )

def main():
    assert os.path.exists(RAW_CSV), f"Missing {RAW_CSV}"

    spark = make_spark()
    spark.sparkContext.setLogLevel("WARN")

    
    df = (
        spark.read
        .option("header", "false")
        .option("inferSchema", "true")
        .option("mode", "DROPMALFORMED")
        .csv(RAW_CSV)
    )

 
    df = df.toDF(*COLS)

 
    ncols = len(df.columns)
    nrows = df.count()

  
    label_dist = df.groupBy("label").count()

   
    missing_exprs = [
        count(when(col(c).isNull() | isnan(col(c)), c)).alias(f"missing_{c}")
        for c in df.columns
    ]
    missing = df.agg(*missing_exprs)

   
    bad_labels = df.filter(~col("label").isin([0.0, 1.0, 0, 1])).count()

   
    df.persist(StorageLevel.MEMORY_AND_DISK)

    
    (
        df.write
        .mode("overwrite")
        .partitionBy("label")
        .parquet(OUT_PARQUET)
    )

   
    stats_df = spark.createDataFrame(
        [(nrows, ncols, bad_labels)],
        ["nrows", "ncols", "bad_labels"]
    ).withColumn("dataset", lit("SUSY"))

    (
        stats_df.coalesce(1)
        .write.mode("overwrite")
        .parquet(OUT_STATS)
    )


    print("\n=== INGESTION SUMMARY ===")
    print(f"Rows: {nrows:,}")
    print(f"Cols: {ncols}")
    print(f"Bad labels: {bad_labels}")

    print("\n=== LABEL DISTRIBUTION ===")
    label_dist.show()

    print("\n=== MISSING VALUES ===")
    missing.show(truncate=False)

    df.unpersist()
    spark.stop()

if __name__ == "__main__":
    main()
