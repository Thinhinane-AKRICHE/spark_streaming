package com.weather.consumer

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions.{col, regexp_extract, udf, current_timestamp}
import org.apache.spark.sql.types._

import java.io.ByteArrayInputStream
import java.awt.Image
import java.awt.image.BufferedImage
import javax.imageio.ImageIO

import ai.onnxruntime._

/**
 * ============================================================================
 *  LE MOTEUR DE PREDICTION (charge le modele .onnx et l'utilise)
 * ============================================================================
 *  - charge le modele UNE SEULE FOIS (lazy val) au premier appel
 *  - preprocessForModel : prepare l'image comme le modele l'attend (pixels 0-255 !)
 *  - predict : donne la meteo predite pour une image
 * ============================================================================
 */
object OnnxModel {

  val IMG_SIZE = 224
  private val MODEL_PATH   = "C:/Users/Sirine/Documents/weather-streaming/model/weather_model.onnx"
  private val CLASSES_PATH = "C:/Users/Sirine/Documents/weather-streaming/model/class_names.json"

  // La liste des 11 categories, dans le MEME ordre que le modele
  lazy val classNames: Array[String] = {
    val src = scala.io.Source.fromFile(CLASSES_PATH)
    val txt = try src.mkString finally src.close()
    txt.trim.stripPrefix("[").stripSuffix("]")
      .split(",")
      .map(_.trim.stripPrefix("\"").stripSuffix("\""))
      .filter(_.nonEmpty)
  }

  // Le modele est charge une seule fois (partage pour toutes les images)
  lazy val env: OrtEnvironment = OrtEnvironment.getEnvironment()
  lazy val session: OrtSession = env.createSession(MODEL_PATH, new OrtSession.SessionOptions())

  /** TRANSFORM : decode + redimensionne 224x224. Pixels 0-255 (PAS de /255 !). */
  def preprocessForModel(bytes: Array[Byte]): Array[Float] = {
    if (bytes == null) return Array.empty[Float]
    try {
      val src = ImageIO.read(new ByteArrayInputStream(bytes))
      if (src == null) return Array.empty[Float]

      val resized = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)
      val g = resized.createGraphics()
      g.drawImage(src.getScaledInstance(IMG_SIZE, IMG_SIZE, Image.SCALE_SMOOTH), 0, 0, null)
      g.dispose()

      val out = new Array[Float](IMG_SIZE * IMG_SIZE * 3)
      var i = 0; var y = 0
      while (y < IMG_SIZE) {
        var x = 0
        while (x < IMG_SIZE) {
          val rgb = resized.getRGB(x, y)
          out(i)     = ((rgb >> 16) & 0xff).toFloat   // R (0-255)
          out(i + 1) = ((rgb >> 8)  & 0xff).toFloat   // G (0-255)
          out(i + 2) = ( rgb        & 0xff).toFloat   // B (0-255)
          i += 3; x += 1
        }
        y += 1
      }
      out
    } catch { case _: Throwable => Array.empty[Float] }
  }

  /** PREDICT : envoie l'image au modele .onnx, renvoie la meteo predite. */
  def predict(pixels: Array[Float]): String = {
    if (pixels == null || pixels.length != IMG_SIZE * IMG_SIZE * 3) return "unknown"
    var tensor: OnnxTensor = null
    var result: OrtSession.Result = null
    try {
      val shape = Array[Long](1L, IMG_SIZE.toLong, IMG_SIZE.toLong, 3L)
      tensor = OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(pixels), shape)

      val inputName = session.getInputNames.iterator().next()
      result = session.run(java.util.Collections.singletonMap(inputName, tensor))

      val outputName = session.getOutputNames.iterator().next()
      val probs = result.get(outputName).get().getValue.asInstanceOf[Array[Array[Float]]](0)

      // on cherche la categorie avec la plus grande probabilite (argmax)
      var best = 0; var bestV = probs(0); var k = 1
      while (k < probs.length) { if (probs(k) > bestV) { bestV = probs(k); best = k }; k += 1 }
      classNames(best)
    } catch { case _: Throwable => "unknown" }
    finally {
      if (result != null) result.close()
      if (tensor != null) tensor.close()
    }
  }
}

/**
 * MICRO-SERVICE 2 - CONSUMER (Scala + Spark Structured Streaming)
 *   READ -> PARSE -> TRANSFORM -> PREDICT -> WRITE
 */
object Consumer {

  def main(args: Array[String]): Unit = {
    val dest       = if (args.length > 0) args(0) else "C:/Users/Sirine/Documents/weather-streaming/dest"
    val output     = if (args.length > 1) args(1) else "C:/Users/Sirine/Documents/weather-streaming/output"
    val checkpoint = output + "/_checkpoint"

    val spark = SparkSession.builder()
      .appName("weather-consumer")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.hadoopConfiguration.set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")

    val schema = StructType(Seq(
      StructField("path",             StringType,    nullable = false),
      StructField("modificationTime", TimestampType, nullable = false),
      StructField("length",           LongType,      nullable = false),
      StructField("content",          BinaryType,    nullable = true)
    ))

    // ---- READ ----
    val images = spark.readStream
      .format("binaryFile")
      .schema(schema)
      .option("pathGlobFilter", "*.jpg")
      .load(dest)

    // ---- PARSE ----
    val parsed = images.select(
      regexp_extract(col("path"), "(img_\\d+)__", 1).as("id"),
      regexp_extract(col("path"), "__([a-zA-Z]+)\\.jpg$", 1).as("label"),
      col("content")
    )

    // ---- TRANSFORM + PREDICT (dans une seule UDF) ----
    // pour chaque image : on la prepare (0-255) PUIS on appelle le modele
    val predictUdf = udf { (b: Array[Byte]) =>
      val pixels = OnnxModel.preprocessForModel(b)   // TRANSFORM
      OnnxModel.predict(pixels)                      // PREDICT
    }
    val predicted = parsed.withColumn("meteo_predite", predictUdf(col("content")))

    // On garde : l'id, la VRAIE meteo (nom de fichier), la meteo PREDITE, l'heure
    val result = predicted.select(
      col("id"),
      col("label").as("vraie_meteo"),
      col("meteo_predite"),
      current_timestamp().as("processed_at")
    )

    // ---- WRITE ----
    val query = result.writeStream
      .foreachBatch { (batchDf: DataFrame, batchId: Long) =>
        val t0 = System.currentTimeMillis()
        batchDf.persist()
        val nbImages = batchDf.count()
        println(s"=== Batch $batchId ===")
        batchDf.show(10, false)
        batchDf.write
          .mode("append")
          .option("header", "true")
          .csv(output)
        batchDf.unpersist()
        val dureeMs = System.currentTimeMillis() - t0
        println(s"[metrics] batch=$batchId images=$nbImages duree_ms=$dureeMs")
        ()
      }
      .option("checkpointLocation", checkpoint)
      .start()

    query.awaitTermination()
  }
}