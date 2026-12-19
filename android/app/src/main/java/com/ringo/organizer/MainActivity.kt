package com.ringo.organizer

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.documentfile.provider.DocumentFile
import androidx.localbroadcastmanager.content.LocalBroadcastManager

class MainActivity : AppCompatActivity() {
    private lateinit var status: TextView
    private lateinit var scanButton: Button
    private lateinit var classifyButton: Button
    private lateinit var stopButton: Button
    private lateinit var progressBar: ProgressBar
    private lateinit var progressText: TextView
    private lateinit var previewText: TextView
    private lateinit var inputPathText: TextView
    private lateinit var outputPathText: TextView

    private val prefs by lazy { getSharedPreferences("ringo_paths", MODE_PRIVATE) }
    private var inputTreeUri: Uri? = null
    private var outputTreeUri: Uri? = null

    private val pickInput = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri ->
        if (uri != null) {
            inputTreeUri = uri
            persist(uri)
            inputPathText.text = "Input: ${displayPath(uri)}"
            scan()
        }
    }

    private val pickOutput = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri ->
        if (uri != null) {
            outputTreeUri = uri
            persist(uri)
            outputPathText.text = "Output: ${displayPath(uri)}"
        }
    }

    private fun persist(uri: Uri) {
        val flags = Intent.FLAG_GRANT_READ_URI_PERMISSION or
            Intent.FLAG_GRANT_WRITE_URI_PERMISSION
        try {
            contentResolver.takePersistableUriPermission(uri, flags)
        } catch (_: SecurityException) {
            // Read-only grant still works for picking; writes may fail gracefully.
            try {
                contentResolver.takePersistableUriPermission(
                    uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            } catch (_: Exception) {
            }
        }
    }

    private fun displayPath(uri: Uri): String {
        val name = DocumentFile.fromTreeUri(this, uri)?.name ?: uri.lastPathSegment ?: "folder"
        return name
    }

    private val progressReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val done = intent?.getIntExtra(ClassifyService.EXTRA_DONE, 0) ?: 0
            val total = intent?.getIntExtra(ClassifyService.EXTRA_TOTAL, 0) ?: 0
            val max = intent?.getIntExtra(ClassifyService.EXTRA_MAX, 100) ?: 100
            val message = intent?.getStringExtra(ClassifyService.EXTRA_MESSAGE) ?: ""
            progressBar.max = max
            progressBar.progress = done
            progressText.text = if (total > 0) "$done / $total" else message
            if (message.isNotBlank()) status.text = message
        }
    }

    private val stateReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val running = intent?.getBooleanExtra(ClassifyService.EXTRA_RUNNING, false) ?: false
            classifyButton.isEnabled = !running
            stopButton.isEnabled = running
            scanButton.isEnabled = !running
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 48, 48, 48)
        }
        val title = TextView(this).apply {
            text = "Ringo Organizer"
            textSize = 24f
        }
        status = TextView(this).apply {
            text = "On-device classification (V7 model). Originals are never modified — " +
                "sorted copies go to your chosen output folder (default: RingoSorted)."
            setPadding(0, 24, 0, 24)
        }
        inputPathText = TextView(this).apply {
            setPadding(0, 12, 0, 0)
        }
        outputPathText = TextView(this).apply {
            setPadding(0, 4, 0, 12)
        }
        val pickInputButton = Button(this).apply {
            text = "Choose Input Folder…"
            setOnClickListener { pickInput.launch(null) }
        }
        val pickOutputButton = Button(this).apply {
            text = "Choose Output Folder…"
            setOnClickListener { pickOutput.launch(null) }
        }
        val resetPathsButton = Button(this).apply {
            text = "Reset to Defaults"
            setOnClickListener {
                inputTreeUri = null
                outputTreeUri = null
                prefs.edit().clear().apply()
                inputPathText.text = "Input: Screenshots / DCIM (default)"
                outputPathText.text = "Output: RingoSorted (default)"
                scan()
            }
        }
        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            visibility = android.view.View.GONE
        }
        progressText = TextView(this).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(0, 8, 0, 16)
            visibility = android.view.View.GONE
        }
        scanButton = Button(this).apply {
            text = "Scan Screenshots"
            setOnClickListener { scan() }
        }
        classifyButton = Button(this).apply {
            text = "Classify All"
            setOnClickListener { startClassification() }
            isEnabled = false
        }
        stopButton = Button(this).apply {
            text = "Stop"
            setOnClickListener { stopClassification() }
            isEnabled = false
        }
        previewText = TextView(this).apply {
            setPadding(0, 24, 0, 0)
            text = ""
        }
        container.addView(title)
        container.addView(status)
        container.addView(inputPathText)
        container.addView(pickInputButton)
        container.addView(outputPathText)
        container.addView(pickOutputButton)
        container.addView(resetPathsButton)
        container.addView(progressBar)
        container.addView(progressText)
        container.addView(scanButton)
        container.addView(classifyButton)
        container.addView(stopButton)
        container.addView(previewText)
        setContentView(container)

        prefs.getString("input_uri", null)?.let {
            inputTreeUri = Uri.parse(it)
            inputPathText.text = "Input: ${displayPath(inputTreeUri!!)}"
        } ?: run { inputPathText.text = "Input: Screenshots / DCIM (default)" }
        prefs.getString("output_uri", null)?.let {
            outputTreeUri = Uri.parse(it)
            outputPathText.text = "Output: ${displayPath(outputTreeUri!!)}"
        } ?: run { outputPathText.text = "Output: RingoSorted (default)" }

        ensurePermissions()
    }

    override fun onStart() {
        super.onStart()
        LocalBroadcastManager.getInstance(this).registerReceiver(
            progressReceiver,
            IntentFilter(ClassifyService.ACTION_PROGRESS),
        )
        LocalBroadcastManager.getInstance(this).registerReceiver(
            stateReceiver,
            IntentFilter(ClassifyService.ACTION_STATE),
        )
    }

    override fun onStop() {
        LocalBroadcastManager.getInstance(this).unregisterReceiver(progressReceiver)
        LocalBroadcastManager.getInstance(this).unregisterReceiver(stateReceiver)
        super.onStop()
    }

    private fun neededPermissions(): Array<String> =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VIDEO)
        } else {
            arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        }

    private fun ensurePermissions() {
        val missing = neededPermissions().filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            scanButton.isEnabled = true
        } else {
            ActivityCompat.requestPermissions(this, missing.toTypedArray(), 42)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 42) {
            val granted = grantResults.all { it == PackageManager.PERMISSION_GRANTED }
            scanButton.isEnabled = granted
            if (!granted) status.text = "Photo permission denied — Ringo needs it to scan Screenshots/DCIM."
        }
    }

    private fun scan() {
        val items = if (inputTreeUri != null) {
            MediaScanner.listImagesInTree(this, inputTreeUri!!)
        } else {
            MediaScanner.listImages(this)
        }
        val source = if (inputTreeUri != null) "chosen input folder" else "Screenshots / DCIM"
        status.text = "Found ${items.size} images in $source."
        classifyButton.isEnabled = items.isNotEmpty()
        previewText.text = items.take(12).joinToString("\n") { "• ${it.displayName}" } +
            if (items.size > 12) "\n… and ${items.size - 12} more" else ""
    }

    private fun startClassification() {
        progressBar.visibility = android.view.View.VISIBLE
        progressText.visibility = android.view.View.VISIBLE
        progressBar.progress = 0
        progressText.text = "0 / …"
        val intent = Intent(this, ClassifyService::class.java).apply {
            action = ClassifyService.ACTION_CLASSIFY
            inputTreeUri?.let { putExtra(ClassifyService.EXTRA_INPUT_URI, it.toString()) }
            outputTreeUri?.let { putExtra(ClassifyService.EXTRA_OUTPUT_URI, it.toString()) }
            putExtra(ClassifyService.EXTRA_OUTPUT_NAME,
                prefs.getString("output_name", "RingoSorted") ?: "RingoSorted")
        }
        ContextCompat.startForegroundService(this, intent)
        classifyButton.isEnabled = false
        stopButton.isEnabled = true
        scanButton.isEnabled = false
        status.text = "Classifying… watch progress here or in the notification."
    }

    private fun stopClassification() {
        val intent = Intent(this, ClassifyService::class.java).apply {
            action = ClassifyService.ACTION_STOP
        }
        startService(intent)
        status.text = "Stopping…"
    }
}
