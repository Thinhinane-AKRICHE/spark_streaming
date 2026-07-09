package com.weather.consumer

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.types._

object ConsumerTest {
  def main(args: Array[String]): Unit = {
    val dest = args.headOption.getOrElse(
      "C:/Users/akric/OneDrive/Desktop/weather_image_recognition/dest"
    )

    val spark = SparkSession.builder()
      .appName("weather-consumer")
      .master("local[*]")
      .config("spark.driver.extraJavaOptions", "--add-opens=java.yse/sun.nio.ch=ALL-UNNAMED")
      .config("spark.executor.extraJavaOptions", "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val schema = StructType(Seq(
      StructField("path", StringType),
      StructField("modificationTime", TimestampType),
      StructField("length", LongType),
      StructField("content", BinaryType)
    ))

    val images = spark.readStream
      .format("binaryFile")
      .schema(schema)
      .option("pathGlobFilter", "*.jpg")
      .load(dest)

    val query = images
      .select(col("path"), col("length").as("bytes"))
      .writeStream
      .format("console")
      .option("truncate", "false")
      .start()

    query.awaitTermination()
  }
}