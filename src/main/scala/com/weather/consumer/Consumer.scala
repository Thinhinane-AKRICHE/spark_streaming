package com.weather.consumer

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions.{col, current_timestamp, regexp_extract, size, udf}
import org.apache.spark.sql.streaming.StreamingQuery
import org.apache.spark.sql.types._

import java.io.ByteArrayInputStream
import java.awt.Image
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.util.concurrent.atomic.AtomicLong

/**
 * MICRO-SERVICE 2 - CONSUMER (Scala + Spark Structured Streaming)
 *
 *   [x] READ      : flux d'images brutes depuis dest/ (binaryFile)
 *   [x] PARSE     : id + label depuis le nom du fichier
 *   [x] TRANSFORM : decoder + redimensionner + normaliser l'image
 *   [ ] SCORE/PREDICT : appliquer le modele      (phase 2)
 *   [x] WRITE     : ecrire le resultat dans output/ (CSV)   <-- NOUVEAU
 */
object Consumer {

  private val IMG_SIZE = 224 // 224x224 = standard ResNet50 (a aligner avec le modele en phase 2)

  /** Decode + redimensionne + normalise une image. Renvoie IMG_SIZE*IMG_SIZE*3 floats. */
  private def preprocess(bytes: Array[Byte]): Array[Float] = {
    if (bytes == null) return Array.empty[Float]
    try {
      val src = ImageIO.read(new ByteArrayInputStream(bytes))   // 1) décoder
      if (src == null) return Array.empty[Float]

      val resized = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB)   // 2) préparer une image 224x224
      val g = resized.createGraphics()
      g.drawImage(src.getScaledInstance(IMG_SIZE, IMG_SIZE, Image.SCALE_SMOOTH), 0, 0, null) // redimensionner
      g.dispose()

      // 3) parcourir chaque pixel et extraire R, G, B normalisés

      val out = new Array[Float](IMG_SIZE * IMG_SIZE * 3)
      var i = 0; var y = 0
      while (y < IMG_SIZE) {
        var x = 0
        while (x < IMG_SIZE) {
          val rgb = resized.getRGB(x, y)
          out(i)     = ((rgb >> 16) & 0xff) / 255f
          out(i + 1) = ((rgb >> 8)  & 0xff) / 255f
          out(i + 2) = ( rgb        & 0xff) / 255f
          i += 3; x += 1
        }
        y += 1
      }
      out
    } catch { case _: Throwable => Array.empty[Float] }
  }

  def main(args: Array[String]): Unit = {
    val dest       = if (args.length > 0) args(0) else "C:/Users/Sirine/Documents/weather-streaming/dest"
    val output     = if (args.length > 1) args(1) else "C:/Users/Sirine/Documents/weather-streaming/output"
    val checkpoint = output + "/_checkpoint"

    val spark = SparkSession.builder()
      .appName("weather-consumer")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.hadoopConfiguration.set("fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")  // ne pas créer les fichiers .crc
    spark.conf.set("spark.sql.streaming.stopGracefullyOnShutdown", "true")

    val schema = StructType(Seq(                                //Déclarer le schéma
      StructField("path",             StringType,    nullable = false),
      StructField("modificationTime", TimestampType, nullable = false),
      StructField("length",           LongType,      nullable = false),
      StructField("content",          BinaryType,    nullable = true)
    ))

    // ---- READ ----       
    //images est ce qu'on appelle un « streaming DataFrame » : un tableau vivant qui grandit Au lieu d'un tableau figé, c'est un tableau où de nouvelles lignes apparaissent au fur et à mesure que des images arrivent dans dest/
    val images = spark.readStream   // lis en streaming           
      .format("binaryFile")         // lis des fichiers binaires
      .schema(schema)               // avec la structure qu'on a déclarée
      .option("pathGlobFilter", "*.jpg")   //ne prends que les fichiers .jpg
      .load(dest)                          //surveille le dossier dest/3

    // ---- PARSE ----
    //Spark lit les images et en fait un tableau à 4 colonnes 
    //On prend le tableau images et on en fabrique un nouveau : on extrait id et label du chemin, on garde content, et on jette le reste.
    val parsed = images.select(
      regexp_extract(col("path"), "(img_\\d+)__", 1).as("id"),
      regexp_extract(col("path"), "__([a-zA-Z]+)\\.jpg$", 1).as("label"),
      col("content")
    )

    // ---- TRANSFORM ----
    //D'abord, c'est quoi une UDF ? Spark sait faire plein de choses sur les colonnes (filtrer, calculer…), 
    // mais il ne sait pas décoder une image JPEG. Une UDF (User Defined Function) permet d'emballer ta propre fonction Scala pour que Spark puisse l'appliquer sur chaque ligne d'une colonne.
    val preprocessUdf = udf((b: Array[Byte]) => preprocess(b)) //fabrique une fonction Spark à partir de ma fonction preprocess
    val transformed = parsed.withColumn("features", preprocessUdf(col("content"))) //ajoute une nouvelle colonne features = applique la UDF sur la colonne content



    // Le resultat ecrit : surtout PAS le vecteur complet, juste les infos utiles.
    //On fabrique le tableau final à écrire : on garde id et label, on remplace les colonnes lourdes (content, features) par juste leur taille (nb_features) et on ajoute l'heure.
    val result = transformed.select(
      col("id"),
      col("label"),
      size(col("features")).as("nb_features"),
      current_timestamp().as("processed_at")
    )

    // ---- WRITE ----
    // foreachBatch : a chaque micro-batch on AFFICHE et on ECRIT en CSV dans output/.
    //On prend chaque paquet de lignes de result et on l'affiche dans le terminal + on l'écrit en CSV dans output/
    @volatile var firstImageTimeMs = -1L
    @volatile var lastImageTimeMs = -1L
    val totalImages = new AtomicLong(0L)
    @volatile var reportPrinted = false
    @volatile var query: StreamingQuery = null

    def printFinalReport(): Unit = this.synchronized {
      if (!reportPrinted) {
        reportPrinted = true
        val total = totalImages.get()
        val startMs = firstImageTimeMs
        val endMs = lastImageTimeMs
        val durationMs = if (startMs >= 0 && endMs >= startMs) endMs - startMs else 0L
        val durationSec = durationMs / 1000.0
        val throughput = if (durationSec > 0) total / durationSec else 0.0
        val lines = Seq(
          "=== RAPPORT FINAL CONSUMER ===",
          s"Images traitées : $total",
          f"Durée totale    : $durationSec%.2f s",
          f"Débit moyen     : $throughput%.2f images/s"
        )

        lines.foreach(println)
        Console.out.flush()
      }
    }

    sys.addShutdownHook {
      printFinalReport()
    }

    query = result.writeStream
      .foreachBatch { (batchDf: DataFrame, batchId: Long) =>
        val t0 = System.currentTimeMillis()
        batchDf.persist()
        val nbImages = batchDf.count()
        if (nbImages > 0) {
          if (firstImageTimeMs < 0) {
            firstImageTimeMs = System.currentTimeMillis()
          }
          lastImageTimeMs = System.currentTimeMillis()
        }
        totalImages.addAndGet(nbImages)
        println(s"=== Batch $batchId ===")
        batchDf.show(false)               // visible dans le terminal
        batchDf.write
          .mode("append")
          .option("header", "true")
          .csv(output)                    // ecrit des fichiers CSV dans output/
        batchDf.unpersist()
        val dureeMs = System.currentTimeMillis() - t0        // <-- NOUVEAU : durée du batch
        println(s"[metrics] batch=$batchId images=$nbImages duree_ms=$dureeMs")  // <-- NOUVEAU
        ()
      }
      .option("checkpointLocation", checkpoint)
      .start()

    try {
      query.awaitTermination()
    } catch {
      case _: InterruptedException =>
        ()
    } finally {
      printFinalReport()
    }
  }
}