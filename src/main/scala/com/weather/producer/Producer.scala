package com.weather.producer

import org.apache.hadoop.fs.{FileSystem, FileUtil, Path}
import org.apache.spark.sql.SparkSession

import scala.collection.mutable.ListBuffer
import scala.util.Random

/**
 * ============================================================================
 *  MICRO-SERVICE 1 - PRODUCER  (Scala + Spark Core, AUCUN streaming)
 * ============================================================================
 *  Regle d'or (rappelee par le prof) : ce service NE MODIFIE PAS la donnee.
 *  Il se contente de COPIER les images telles quelles, au compte-gouttes,
 *  depuis `dataset/` vers `dest/`, en utilisant UNIQUEMENT le FileSystem Hadoop.
 *
 *  - contenu des images : IDENTIQUE (aucune transformation, aucune conversion)
 *  - renommage : autorise (on encode le label dans le nom du fichier)
 *  - c'est aussi notre GENERATEUR DE CHARGE pour les tests de robustesse
 *    (on fera varier batchSize et intervalMs).
 * ============================================================================
 */
object Producer {


  val BASE: String = "C:/Users/akric/OneDrive/Desktop/weather_image_recognition"
  val DEFAULT_SOURCE: String = s"$BASE/dataset"
  val DEFAULT_DEST: String   = s"$BASE/dest"

  /** structure qui regroupe tous les réglages  */
  case class Config(
                     source: String = DEFAULT_SOURCE,
                     dest: String = DEFAULT_DEST,
                     batchSize: Int = 50,        // combien d'images on copie a chaque fois
                     intervalMs: Long = 1000,   // tous les combien de temps (en ms)
                     recursive: Boolean = true, // descendre dans les sous-dossiers (= les classes) -> true ici
                     limit: Int = -1,           // nb max d'images a envoyer (-1 = tout le dataset)
                     shuffle: Boolean = true    // melanger l'ordre des images
                   )

  def parseArgs(args: List[String], c: Config): Config = args match {
    case Nil                       => c
    case "--source" :: v :: t      => parseArgs(t, c.copy(source = v))
    case "--dest" :: v :: t        => parseArgs(t, c.copy(dest = v))
    case "--batch-size" :: v :: t  => parseArgs(t, c.copy(batchSize = v.toInt))
    case "--interval-ms" :: v :: t => parseArgs(t, c.copy(intervalMs = v.toLong))
    case "--recursive" :: v :: t   => parseArgs(t, c.copy(recursive = v.toBoolean))
    case "--limit" :: v :: t       => parseArgs(t, c.copy(limit = v.toInt))
    case "--shuffle" :: v :: t     => parseArgs(t, c.copy(shuffle = v.toBoolean))
    case other :: t                => println(s"[warn] argument ignore: $other"); parseArgs(t, c)
  }

  def main(args: Array[String]): Unit = {
    val cfg = parseArgs(args.toList, Config())  //lire les reglages
    println(s"[producer] config = $cfg")

    // (1) SparkSession = Spark Core. local[*] = machine locale, tous les coeurs.
    val spark = SparkSession.builder()
      .appName("weather-producer")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    // Le FileSystem Hadoop fourni par Spark : c'est lui qui lit ET copie les images.
    val fs = FileSystem.get(spark.sparkContext.hadoopConfiguration)
    fs.setWriteChecksum(false) // empeche Hadoop de creer les fichiers .crc

    try {
      // (2) parcourt les images et garde les .jpg/.png, et pour chacune note son chemin + son label
      val files = listImages(fs, cfg.source, cfg.recursive)
      println(s"[producer] ${files.size} images trouvees dans ${cfg.source}")
      if (files.isEmpty) {
        println("[producer] AUCUNE image trouvee : verifie BASE et recursive=true.")
      }

      // (3) Melanger + limiter si demande
      val ordered = if (cfg.shuffle) Random.shuffle(files) else files  //On mélange l'ordre (pour ne pas envoyer toutes les rain à la suite)
      val toSend  = if (cfg.limit > 0) ordered.take(cfg.limit) else ordered

      // Créer le dossier dest/ s'il n'existe pas
      fs.mkdirs(new Path(cfg.dest))

      // (4) Copie au compte-gouttes : paquets de `batchSize`, toutes les `intervalMs`.
      var counter = 0
      toSend.grouped(cfg.batchSize).foreach { batch =>   // découper la liste en petits paquets de batchSize images
        batch.foreach { case (srcPath, label) =>
          counter += 1
          val ext     = extOf(srcPath)
          val newName = f"img_$counter%06d__$label.$ext" // renommage autorise (label encode dans le nom)
          copyAtomic(fs, srcPath, cfg.dest, newName)      // <-- copie IDENTIQUE + placement atomique
          println(s"[producer] copie $newName")
        }
        Thread.sleep(cfg.intervalMs)                      // <-- l'intervalle qui simule le flux  mettre le programme en pause pendant intervalMs
      }

      println(s"[producer] termine : $counter images copiees dans ${cfg.dest}")
    } finally {
      spark.stop()
    }
  }

  /** Liste les images (jpg/jpeg/png) sous `source`, avec leur label (= dossier parent). */
  def listImages(fs: FileSystem, source: String, recursive: Boolean): List[(String, String)] = {
    val it  = fs.listFiles(new Path(source), recursive) // recursive=true -> descend dans les classes
    val buf = ListBuffer[(String, String)]()
    while (it.hasNext) {
      val p    = it.next().getPath
      val name = p.getName.toLowerCase
      if (name.endsWith(".jpg") || name.endsWith(".jpeg") || name.endsWith(".png")) {
        buf += ((p.toString, p.getParent.getName)) // (cheminImage, label)
      }
    }
    buf.toList
  }

  /** Extension d'origine, pour ne pas alterer le type du fichier. */
  def extOf(path: String): String = {
    val n = path.toLowerCase
    if (n.endsWith(".jpeg")) "jpeg" else if (n.endsWith(".png")) "png" else "jpg"
  }

  /**
   * COPIE ATOMIQUE d'une image, via le FileSystem Hadoop, SANS modifier le contenu :
   *   1) on copie les octets dans un fichier caché dont le nom commence par "."  -> Spark l'IGNORE
   *   2) on RENOMME quand 100 % finie pour retirer le point  -> l'image apparait d'un coup, complete
   * Le consumer ne verra donc jamais une image a moitie copiee.
   */
  def copyAtomic(fs: FileSystem, srcPath: String, destDir: String, newName: String): Unit = {
    val src = new Path(srcPath)                  // l'image d'origine (dans dataset/)
    val tmp = new Path(destDir, "." + newName)  // destination TEMPORAIRE (cachée : commence par .)
    val dst = new Path(destDir, newName)       // nom final, visible par le consumer

    // copie des octets a l'identique (aucune transformation)
    FileUtil.copy(fs, src, fs, tmp, /*deleteSource=*/ false, /*overwrite=*/ true, fs.getConf)

    // renomme tmp -> dst (enlève le point) : apparition atomique
    if (!fs.rename(tmp, dst)) {   // rename renvoie false si dst existe déjà
      fs.delete(dst, false)       // on supprime l'ancien
      fs.rename(tmp, dst)         // et on renomme à nouvea
    }
  }
}
