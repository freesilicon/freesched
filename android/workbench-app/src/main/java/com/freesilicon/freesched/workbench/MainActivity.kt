// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.freesilicon.freesched.policy.ReferenceModelManifest
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Minimal Phase 1 gate Activity (no full Compose UI until the unrooted CPU + FreePVR
 * critical gate passes per D17).
 */
class MainActivity : Activity() {
    private val running = AtomicBoolean(false)
    private lateinit var statusView: TextView
    private val lines = mutableListOf<String>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0E0F12"))
            setPadding(40, 180, 40, 64)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        val title = TextView(this).apply {
            text = "FreeSched Workbench — Phase 1 Gate"
            setTextColor(Color.parseColor("#F2F3F5"))
            textSize = 18f
            typeface = Typeface.DEFAULT_BOLD
        }
        val subtitle = TextView(this).apply {
            text = "Unrooted APK proof · CPU + explicit FreePVR + Stock Vulkan"
            setTextColor(Color.parseColor("#9BA1AE"))
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setPadding(0, 8, 0, 24)
        }
        val pickBtn = Button(this).apply {
            text = "Import GGUF & Run Phase 1 Gate"
            setOnClickListener {
                val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivityForResult(i, REQ_PICK_MODEL)
            }
        }
        val runBtn = Button(this).apply {
            text = "Run Phase 1 Gate (App Files)"
            setOnClickListener {
                val modelName = intent?.getStringExtra("model_name")
                    ?: ReferenceModelManifest.QWEN3_4B_FILENAME
                startGate(modelName)
            }
        }
        statusView = TextView(this).apply {
            text = "Ready."
            setTextColor(Color.parseColor("#F2F3F5"))
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setPadding(0, 24, 0, 24)
        }
        val scroll = ScrollView(this).apply {
            addView(statusView)
        }
        root.addView(title)
        root.addView(subtitle)
        root.addView(pickBtn)
        root.addView(runBtn)
        root.addView(
            scroll,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f,
            ),
        )
        setContentView(root)

        val uriExtra = intent?.data
        if (intent?.getStringExtra("gate_mode") == "phase1") {
            if (uriExtra != null) {
                startGateUri(uriExtra, intent.getStringExtra("model_name") ?: "saf_model.gguf")
            } else {
                val modelName = intent.getStringExtra("model_name")
                    ?: ReferenceModelManifest.QWEN3_4B_FILENAME
                startGate(modelName)
            }
        }
    }

    @Deprecated("Phase 1 minimal Activity without AndroidX")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_PICK_MODEL && resultCode == RESULT_OK) {
            val uri = data?.data ?: return
            try {
                contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            } catch (_: SecurityException) {
                // Temporary read grant is sufficient for the single gate run.
            }
            startGateUri(uri, ReferenceModelManifest.QWEN3_4B_FILENAME)
        }
    }

    private fun startGateUri(uri: Uri, label: String) {
        if (!running.compareAndSet(false, true)) return
        appendLine("Starting Phase 1 gate via SAF URI ($label)...")
        Thread {
            try {
                val runner = Phase1GateRunner(applicationContext) { msg ->
                    appendLine(msg)
                }
                val reportFile = runner.runFromUri(uri, label)
                appendLine("Saved report: ${reportFile.name}")
            } catch (t: Throwable) {
                appendLine("FATAL: ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                running.set(false)
            }
        }.start()
    }

    companion object {
        private const val REQ_PICK_MODEL = 1001
    }

    private fun startGate(modelName: String) {
        if (!running.compareAndSet(false, true)) return
        appendLine("Starting Phase 1 gate for $modelName...")
        Thread {
            try {
                val runner = Phase1GateRunner(applicationContext) { msg ->
                    appendLine(msg)
                }
                val reportFile = runner.run(modelName)
                appendLine("Saved report: ${reportFile.name}")
            } catch (t: Throwable) {
                appendLine("FATAL: ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                running.set(false)
            }
        }.start()
    }

    private fun appendLine(msg: String) {
        runOnUiThread {
            lines += msg
            statusView.text = lines.joinToString("\n")
        }
    }
}
