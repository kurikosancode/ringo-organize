package com.ringo.organizer

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.net.Uri
import androidx.core.app.NotificationCompat
import androidx.documentfile.provider.DocumentFile
import androidx.localbroadcastmanager.content.LocalBroadcastManager
import java.io.File
import java.io.FileOutputStream

/**
 * Background classification: copies each MediaStore image into
 * RingoSorted/<Category>/ (originals untouched) and appends a line
 * to report.csv. Broadcasts progress to MainActivity and supports
 * ACTION_STOP between images. Cloud sync is a later phase.
 */
class ClassifyService : Service() {
    companion object {
        const val ACTION_CLASSIFY = "com.ringo.organizer.CLASSIFY"
        const val ACTION_STOP = "com.ringo.organizer.STOP"
        const val ACTION_PROGRESS = "com.ringo.organizer.PROGRESS"
        const val ACTION_STATE = "com.ringo.organizer.STATE"
        const val EXTRA_DONE = "done"
        const val EXTRA_TOTAL = "total"
        const val EXTRA_MAX = "max"
        const val EXTRA_MESSAGE = "message"
        const val EXTRA_RUNNING = "running"
        const val EXTRA_INPUT_URI = "input_uri"
        const val EXTRA_OUTPUT_URI = "output_uri"
        const val EXTRA_OUTPUT_NAME = "output_name"
        const val CHANNEL_ID = "ringo_classify"
    }

    @Volatile private var stopRequested = false
    @Volatile private var running = false
    @Volatile private var inputUriString: String? = null
    @Volatile private var outputUriString: String? = null
    @Volatile private var outputName: String = "RingoSorted"

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopRequested = true
            updateNotification("Stopping…")
            broadcastProgress(0, 0, 100, "Stopping…")
            return START_NOT_STICKY
        }
        if (running) return START_NOT_STICKY
        running = true
        stopRequested = false
        inputUriString = intent?.getStringExtra(EXTRA_INPUT_URI)
        outputUriString = intent?.getStringExtra(EXTRA_OUTPUT_URI)
        outputName = intent?.getStringExtra(EXTRA_OUTPUT_NAME) ?: "RingoSorted"
        broadcastState(true)
        startForegroundWithNotification("Starting…")
        Thread {
            try {
                runClassification()
            } catch (t: Throwable) {
                updateNotification("Error: ${t.message}")
                broadcastProgress(0, 0, 100, "Error: ${t.message}")
            } finally {
                running = false
                broadcastState(false)
                stopSelf()
            }
        }.start()
        return START_NOT_STICKY
    }

    private fun runClassification() {
        val bundle = ModelBundle.load(this)
        val classifier = Classifier(this, bundle)
        val inputUri = inputUriString?.let { Uri.parse(it) }
        val items = if (inputUri != null) {
            MediaScanner.listImagesInTree(this, inputUri)
        } else {
            MediaScanner.listImages(this)
        }
        val outputUri = outputUriString?.let { Uri.parse(it) }
        val outRoot = File(getExternalFilesDir(null), outputName.ifBlank { "RingoSorted" })
        outRoot.mkdirs()
        val report = File(outRoot, "report.csv")
        val freshReport = !report.exists()
        broadcastProgress(0, items.size, items.size.coerceAtLeast(1), "Classifying…")
        FileOutputStream(report, true).use { out ->
            if (freshReport) {
                out.write("filename,predicted,folder,confidence,margin,reason\n".toByteArray())
            }
            var done = 0
            for (item in items) {
                if (stopRequested) {
                    val msg = "Stopped at $done / ${items.size}"
                    updateNotification(msg)
                    broadcastProgress(done, items.size, items.size.coerceAtLeast(1), msg)
                    return
                }
                val bitmap = MediaScanner.loadBitmap(this, item.uri) ?: continue
                val result = classifier.classify(bitmap)
                val copied = copyToOutput(item, result.folder, outputUri, outRoot)
                if (!copied) continue
                val line = listOf(
                    item.displayName, result.label, result.folder,
                    "%.3f".format(result.confidence), "%.3f".format(result.margin),
                    "on-device V7 blend",
                ).joinToString(",") { "\"${it.replace("\"", "\"\"")}\"" }
                out.write((line + "\n").toByteArray())
                out.flush()
                done++
                updateNotification("Classified $done / ${items.size}")
                broadcastProgress(done, items.size, items.size.coerceAtLeast(1),
                    "Classifying ${item.displayName}")
            }
        }
        val msg = "Done: ${items.size} images → ${outputName.ifBlank { "RingoSorted" }}"
        updateNotification(msg)
        broadcastProgress(items.size, items.size, items.size.coerceAtLeast(1), msg)
    }

    /** Copy [item] into <output>/<folder>/, via SAF tree or app-private dir. */
    private fun copyToOutput(
        item: MediaItem, folder: String, outputUri: Uri?, outRoot: File,
    ): Boolean {
        return if (outputUri != null) {
            val tree = DocumentFile.fromTreeUri(this, outputUri) ?: return false
            val catDir = tree.findFile(folder) ?: tree.createDirectory(folder) ?: return false
            var dest = catDir.findFile(item.displayName)
            if (dest == null) {
                val mime = contentResolver.getType(item.uri) ?: "image/*"
                dest = catDir.createFile(mime, item.displayName) ?: return false
            }
            contentResolver.openInputStream(item.uri)?.use { input ->
                contentResolver.openOutputStream(dest.uri, "wt")?.use { output ->
                    input.copyTo(output)
                } ?: return false
            }
            true
        } else {
            val destDir = File(outRoot, folder).apply { mkdirs() }
            val dest = uniqueFile(destDir, item.displayName)
            contentResolver.openInputStream(item.uri)?.use { input ->
                FileOutputStream(dest).use { input.copyTo(it) }
            } ?: return false
            true
        }
    }

    private fun broadcastProgress(done: Int, total: Int, max: Int, message: String) {
        val intent = Intent(ACTION_PROGRESS).apply {
            putExtra(EXTRA_DONE, done)
            putExtra(EXTRA_TOTAL, total)
            putExtra(EXTRA_MAX, max)
            putExtra(EXTRA_MESSAGE, message)
        }
        LocalBroadcastManager.getInstance(this).sendBroadcast(intent)
    }

    private fun broadcastState(isRunning: Boolean) {
        val intent = Intent(ACTION_STATE).apply {
            putExtra(EXTRA_RUNNING, isRunning)
        }
        LocalBroadcastManager.getInstance(this).sendBroadcast(intent)
    }

    private fun uniqueFile(dir: File, name: String): File {
        var candidate = File(dir, name)
        if (!candidate.exists()) return candidate
        val dot = name.lastIndexOf('.')
        val stem = if (dot > 0) name.substring(0, dot) else name
        val ext = if (dot > 0) name.substring(dot) else ""
        var i = 1
        while (true) {
            candidate = File(dir, "$stem ($i)$ext")
            if (!candidate.exists()) return candidate
            i++
        }
    }

    private fun startForegroundWithNotification(text: String) {
        val manager = getSystemService(NotificationManager::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "Classification", NotificationManager.IMPORTANCE_LOW)
            )
        }
        val notification = buildNotification(text, 0, 100)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(1, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(1, notification)
        }
    }

    private fun updateNotification(text: String) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(1, buildNotification(text, 0, 0))
    }

    private fun buildNotification(text: String, progress: Int, max: Int): Notification {
        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_search)
            .setContentTitle("Ringo Organizer")
            .setContentText(text)
            .setOngoing(true)
        if (max > 0) {
            builder.setProgress(max, progress, false)
        }
        return builder.build()
    }
}
