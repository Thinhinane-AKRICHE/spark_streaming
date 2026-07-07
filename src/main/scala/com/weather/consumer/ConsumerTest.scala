package com.weather.consumer


import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions.{col, length}

/**
 * TEST RAPIDE (jetable) : est-ce que Spark Structured Streaming accepte de lire
 * un dossier d'images brutes (format "binaryFile") en streaming ?
 *
 *  - S'il AFFICHE des lignes (path + bytes)  -> OUI : on pourra lire les images directement.
 *  - S'il LANCE une erreur "does not support streamed reading" -> NON : il faudra passer par Kafka.
 */
object ConsumerTest {
  def main(args: Array[String]): Unit = {
    val dest = args.headOption.getOrElse("C:/Users/Sirine/Documents/weather-streaming/dest")

    val spark = SparkSession.builder()
      .appName("consumer-test")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    // On tente de "streamer" le dossier dest au format binaryFile.
    // 1) On lit le schema depuis les images deja presentes (lecture batch normale)
    val schema = spark.read.format("binaryFile").load(dest).schema

// 2) On reutilise ce schema pour le flux
    val images = spark.readStream
      .format("binaryFile")
      .schema(schema)
      .option("pathGlobFilter", "*.jpg")
      .load(dest)

    // On affiche juste le chemin + la taille en octets de chaque image recue.
    val query = images
      .select(col("path"), length(col("content")).as("bytes"))
      .writeStream
      .format("console")
      .option("truncate", "false")
      .start()

    query.awaitTermination() // tourne en continu : fais Ctrl+C pour arreter
  }
}