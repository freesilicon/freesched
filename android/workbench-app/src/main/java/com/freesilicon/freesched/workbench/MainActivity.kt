// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.workbench.ui.ChatTurn
import com.freesilicon.freesched.workbench.ui.CompareProfile
import com.freesilicon.freesched.workbench.ui.TactilePrecisionTheme
import com.freesilicon.freesched.workbench.ui.WorkbenchApp
import com.freesilicon.freesched.workbench.ui.WorkbenchController
import com.freesilicon.freesched.workbench.ui.WorkbenchUiState
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val workerExecutor = Executors.newSingleThreadExecutor()
    private lateinit var controller: WorkbenchController
    private var uiState by mutableStateOf(WorkbenchUiState())

    private val openModelLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        try {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (_: SecurityException) {
            // Transient SAF permission is sufficient for the active session.
        }
        val initial = controller.inspectSafModel(uri)
        uiState = uiState.copy(
            importedModel = initial,
            statusNotice = "Hashing ${initial.displayName}...",
        )
        ioExecutor.execute {
            val verified = controller.hashAndVerifyModel(initial)
            runOnUiThread {
                uiState = uiState.copy(
                    importedModel = verified,
                    statusNotice = if (verified.oomAllowed) {
                        "Ready: ${verified.displayName}"
                    } else {
                        "Pre-load OOM guard refused model: ${verified.oomReason}"
                    },
                )
                if (intent?.getStringExtra("gate_mode") == "phase1") {
                    launchAutomatedGate(uri, verified.displayName)
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        controller = WorkbenchController(applicationContext)

        refreshHardware()

        setContent {
            TactilePrecisionTheme(dynamicColor = false) {
                WorkbenchApp(
                    state = uiState,
                    onPickModel = { openModelLauncher.launch(arrayOf("*/*")) },
                    onOpenUrl = { url ->
                        try {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                        } catch (_: Exception) {
                            uiState = uiState.copy(statusNotice = "No browser found to open link")
                        }
                    },
                    onSelectBackend = { backend ->
                        uiState = uiState.copy(
                            selectedBackend = backend,
                            lastBackendUsed = when (backend) {
                                BackendId.AUTO -> "Auto (CPU)"
                                BackendId.CPU -> "CPU (ARM64)"
                                BackendId.FREEPVR -> "FreePVR (experimental)"
                                BackendId.STOCK_VULKAN -> "Stock Vulkan (experimental)"
                            },
                        )
                    },
                    onSendPrompt = ::sendChatPrompt,
                    onStopGeneration = { controller.cancelActiveRun() },
                    onClearChat = {
                        uiState = uiState.copy(turns = emptyList(), streamingReply = "", statusNotice = "Session cleared")
                    },
                    onCopyText = ::copyToClipboard,
                    onSelectProfile = { p -> uiState = uiState.copy(compareProfile = p) },
                    onToggleFp32 = { uiState = uiState.copy(includeFp32Check = !uiState.includeFp32Check) },
                    onRunCompare = ::runCompareSuite,
                    onShareReceipt = ::shareReceiptJson,
                    onRefreshHardware = ::refreshHardware,
                )
            }
        }

        if (intent?.getStringExtra("gate_mode") == "phase1") {
            val modelName = intent.getStringExtra("model_name") ?: DEFAULT_MODEL
            runAutomatedGateAppFiles(modelName)
        }
    }

    private fun refreshHardware() {
        ioExecutor.execute {
            val snap = controller.probeHardware()
            runOnUiThread {
                uiState = uiState.copy(hardware = snap)
            }
        }
    }

    private fun sendChatPrompt(prompt: String) {
        val model = uiState.importedModel ?: return
        if (!model.oomAllowed) {
            uiState = uiState.copy(statusNotice = "Refused by OOM guard: ${model.oomReason}")
            return
        }
        val userTurn = ChatTurn(role = "user", text = prompt)
        val boundedHistory = (uiState.turns + userTurn).takeLast(MAX_MEMORY_TURNS)
        val promptChain = buildString {
            boundedHistory.forEach { t ->
                if (t.role == "user") append("User: ").append(t.text).append('\n')
                else append("Assistant: ").append(t.text).append('\n')
            }
            append("Assistant:")
        }
        val backend = uiState.selectedBackend
        keepScreenOn(true)
        uiState = uiState.copy(
            turns = boundedHistory,
            streamingReply = "",
            isGenerating = true,
            statusNotice = null,
        )

        workerExecutor.execute {
            val streamBuf = StringBuilder()
            try {
                val res = controller.runChatTurn(model, backend, promptChain) { piece ->
                    streamBuf.append(piece)
                    val snapshotText = streamBuf.toString()
                    runOnUiThread {
                        uiState = uiState.copy(streamingReply = snapshotText)
                    }
                }
                val drv = res.optJSONObject("driver")
                val ok = res.optBoolean("ok", false)
                val outText = res.optString("output_text", streamBuf.toString())
                val ttft = if (res.has("ttft_ms") && !res.isNull("ttft_ms")) res.optDouble("ttft_ms") else null
                val tps = if (res.has("decode_tps") && !res.isNull("decode_tps")) res.optDouble("decode_tps") else null
                val driverName = drv?.optString("driver_name").orEmpty().ifBlank { res.optString("actual_backend") }
                val driverInfo = drv?.optString("driver_info").orEmpty()
                val mockCount = drv?.optLong("vk_mock_fallbacks", 0L) ?: 0L
                val replyTurn = ChatTurn(
                    role = "assistant",
                    text = if (ok) outText.trim() else "Error: ${res.optString("failure_reason", "inference failed")}",
                    backendLabel = driverName,
                    ttftMs = ttft,
                    decodeTps = tps,
                    driverLine = "$driverName ($driverInfo)",
                )
                runOnUiThread {
                    uiState = uiState.copy(
                        turns = (uiState.turns + replyTurn).takeLast(MAX_MEMORY_TURNS),
                        streamingReply = "",
                        isGenerating = false,
                        lastBackendUsed = driverName,
                        lastDriverVerified = "Verified: $driverName ${if (driverInfo.isNotBlank()) "· $driverInfo" else ""}".trim(),
                        lastFallbackCount = mockCount,
                        lastTtftMs = ttft,
                        lastDecodeTps = tps,
                    )
                    keepScreenOn(false)
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    uiState = uiState.copy(
                        isGenerating = false,
                        streamingReply = "",
                        statusNotice = "Worker error: ${t.message ?: t.javaClass.simpleName}",
                    )
                    keepScreenOn(false)
                }
            }
        }
    }

    private fun runCompareSuite() {
        val model = uiState.importedModel ?: return
        if (!model.oomAllowed) {
            uiState = uiState.copy(statusNotice = "Refused by OOM guard: ${model.oomReason}")
            return
        }
        val profile = uiState.compareProfile
        val includeFp32 = uiState.includeFp32Check
        val hw = uiState.hardware
        keepScreenOn(true)
        uiState = uiState.copy(
            isComparing = true,
            compareProgress = "Starting ${profile.label} 3-way proof...",
            compareLegs = emptyList(),
            compareFp32Summary = null,
            receiptJson = null,
        )
        workerExecutor.execute {
            try {
                val res = controller.runCompare(model, profile, includeFp32, hw) { msg ->
                    runOnUiThread {
                        uiState = uiState.copy(compareProgress = msg)
                    }
                }
                runOnUiThread {
                    val fpvr = res.legs.firstOrNull { it.legId == "freepvr" }
                    uiState = uiState.copy(
                        isComparing = false,
                        compareProgress = "Completed (${res.validityStatus})",
                        compareLegs = res.legs,
                        compareFp32Summary = res.fp32Summary,
                        receiptJson = res.receiptJson,
                        receiptValidStatus = res.validityStatus,
                        lastDecodeTps = fpvr?.decodeTps ?: uiState.lastDecodeTps,
                        lastTtftMs = fpvr?.ttftMs ?: uiState.lastTtftMs,
                        lastDriverVerified = fpvr?.let { "Verified: ${it.driverName} · ${it.driverInfo}" } ?: uiState.lastDriverVerified,
                    )
                    keepScreenOn(false)
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    uiState = uiState.copy(
                        isComparing = false,
                        compareProgress = "Compare failed: ${t.message ?: t.javaClass.simpleName}",
                    )
                    keepScreenOn(false)
                }
            }
        }
    }

    private fun launchAutomatedGate(uri: Uri, label: String) {
        keepScreenOn(true)
        workerExecutor.execute {
            try {
                val runner = Phase1GateRunner(applicationContext) { msg ->
                    runOnUiThread { uiState = uiState.copy(statusNotice = msg) }
                }
                runner.runFromUri(uri, label)
            } finally {
                runOnUiThread { keepScreenOn(false) }
            }
        }
    }

    private fun runAutomatedGateAppFiles(modelName: String) {
        keepScreenOn(true)
        workerExecutor.execute {
            try {
                val runner = Phase1GateRunner(applicationContext) { msg ->
                    runOnUiThread { uiState = uiState.copy(statusNotice = msg) }
                }
                runner.run(modelName)
            } finally {
                runOnUiThread { keepScreenOn(false) }
            }
        }
    }

    private fun keepScreenOn(enable: Boolean) {
        if (enable) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun copyToClipboard(label: String, text: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText(label, text))
        uiState = uiState.copy(statusNotice = "Copied $label")
    }

    private fun shareReceiptJson(json: String) {
        val share = Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            putExtra(Intent.EXTRA_SUBJECT, "freesched.bench.v1 receipt")
            putExtra(Intent.EXTRA_TEXT, json)
        }
        startActivity(Intent.createChooser(share, "Export redacted freesched.bench.v1 receipt"))
    }

    override fun onDestroy() {
        ioExecutor.shutdownNow()
        workerExecutor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val DEFAULT_MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
        private const val MAX_MEMORY_TURNS = 16
    }
}
