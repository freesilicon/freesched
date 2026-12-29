// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.workbench.ui.ChatTurn
import com.freesilicon.freesched.workbench.ui.TactilePrecisionTheme
import com.freesilicon.freesched.workbench.ui.WorkbenchApp
import com.freesilicon.freesched.workbench.ui.WorkbenchController
import com.freesilicon.freesched.workbench.ui.WorkbenchUiState
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * In-memory process-scoped session holder (D18: zero disk/DB persistence).
 * Survives Activity recreation on rotation, foldable resize, or locale/density changes
 * without dropping imported SAF models, chat transcripts, Compare results, or active runs.
 */
private object WorkbenchSessionHolder {
    val ioExecutor = Executors.newSingleThreadExecutor()
    val workerExecutor = Executors.newSingleThreadExecutor()
    val mainHandler = Handler(Looper.getMainLooper())
    val operationBusy = AtomicBoolean(false)
    var uiState by mutableStateOf(WorkbenchUiState())

    @Volatile
    private var controllerRef: WorkbenchController? = null

    fun controller(appContext: Context): WorkbenchController {
        val existing = controllerRef
        if (existing != null) return existing
        return synchronized(this) {
            controllerRef ?: WorkbenchController(appContext.applicationContext).also { controllerRef = it }
        }
    }

    fun updateState(transform: (WorkbenchUiState) -> WorkbenchUiState) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            uiState = transform(uiState)
        } else {
            mainHandler.post { uiState = transform(uiState) }
        }
    }
}

class MainActivity : ComponentActivity() {
    private val openModelLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        try {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (_: SecurityException) {
            // Transient SAF permission is sufficient for the active session.
        }
        val controller = WorkbenchSessionHolder.controller(applicationContext)
        val initial = controller.inspectSafModel(uri)
        WorkbenchSessionHolder.updateState {
            it.copy(
                importedModel = initial,
                statusNotice = "Hashing ${initial.displayName}...",
            )
        }
        val isGateIntent = intent?.getStringExtra("gate_mode") == "phase1"
        WorkbenchSessionHolder.ioExecutor.execute {
            val verified = controller.hashAndVerifyModel(initial)
            WorkbenchSessionHolder.updateState {
                it.copy(
                    importedModel = verified,
                    statusNotice = if (verified.oomAllowed) {
                        "Ready: ${verified.displayName}"
                    } else {
                        "Pre-load OOM guard refused model: ${verified.oomReason}"
                    },
                )
            }
            if (isGateIntent) {
                launchAutomatedGate(uri, verified.displayName)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        WorkbenchSessionHolder.controller(applicationContext)

        if (savedInstanceState == null) {
            refreshHardware()
        }

        setContent {
            val state = WorkbenchSessionHolder.uiState
            val activeWork = state.isBusy
            LaunchedEffect(activeWork) {
                keepScreenOn(activeWork)
            }
            TactilePrecisionTheme(dynamicColor = false) {
                WorkbenchApp(
                    state = state,
                    onPickModel = { openModelLauncher.launch(arrayOf("*/*")) },
                    onOpenUrl = { url ->
                        try {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                        } catch (_: Exception) {
                            WorkbenchSessionHolder.updateState {
                                it.copy(statusNotice = "No browser found to open link")
                            }
                        }
                    },
                    onSelectBackend = { backend ->
                        WorkbenchSessionHolder.updateState {
                            val sme2 = it.hardware.cpuSme2Available
                            it.copy(
                                selectedBackend = backend,
                                lastBackendUsed = when (backend) {
                                    BackendId.AUTO -> if (sme2) "Auto (FreeSched SME2)" else "Auto (CPU)"
                                    BackendId.CPU -> if (sme2) "FreeSched CPU_SME2" else "CPU (ARM64)"
                                    BackendId.FREEPVR -> "FreePVR (experimental)"
                                    BackendId.STOCK_VULKAN -> "Stock Vulkan (experimental)"
                                },
                            )
                        }
                    },
                    onSendPrompt = ::sendChatPrompt,
                    onStopGeneration = {
                        if (WorkbenchSessionHolder.uiState.isGenerating) {
                            WorkbenchSessionHolder.controller(applicationContext).cancelActiveRun()
                        }
                    },
                    onClearChat = {
                        if (!WorkbenchSessionHolder.uiState.isBusy) {
                            WorkbenchSessionHolder.updateState {
                                it.copy(turns = emptyList(), streamingReply = "", statusNotice = "Session cleared")
                            }
                        }
                    },
                    onCopyText = ::copyToClipboard,
                    onSelectProfile = { p ->
                        WorkbenchSessionHolder.updateState { it.copy(compareProfile = p) }
                    },
                    onToggleFp32 = {
                        WorkbenchSessionHolder.updateState { it.copy(includeFp32Check = !it.includeFp32Check) }
                    },
                    onRunCompare = ::runCompareSuite,
                    onShareReceipt = ::shareReceiptJson,
                    onRefreshHardware = ::refreshHardware,
                )
            }
        }

        if (savedInstanceState == null && intent?.getStringExtra("gate_mode") == "phase1") {
            val modelName = intent.getStringExtra("model_name") ?: DEFAULT_MODEL
            val dataUri = intent.data
            if (dataUri != null) {
                launchAutomatedGate(dataUri, modelName)
            } else {
                runAutomatedGateAppFiles(modelName)
            }
        }
    }

    private fun refreshHardware() {
        val controller = WorkbenchSessionHolder.controller(applicationContext)
        WorkbenchSessionHolder.ioExecutor.execute {
            val snap = controller.probeHardware()
            WorkbenchSessionHolder.updateState { cur ->
                val defaultLabel = if (cur.lastDecodeTps == null && cur.selectedBackend == BackendId.AUTO) {
                    if (snap.cpuSme2Available) "Auto (FreeSched SME2)" else "Auto (CPU)"
                } else {
                    cur.lastBackendUsed
                }
                val defaultDriver = if (cur.lastDecodeTps == null && cur.selectedBackend == BackendId.AUTO) {
                    if (snap.cpuSme2Available) {
                        "Verified: FreeSched CPU_SME2 (512-bit default)"
                    } else {
                        "Verified: CPU (ARM64 NEON default)"
                    }
                } else {
                    cur.lastDriverVerified
                }
                cur.copy(
                    hardware = snap,
                    lastBackendUsed = defaultLabel,
                    lastDriverVerified = defaultDriver,
                )
            }
        }
    }

    private fun buildBoundedPromptChain(history: List<ChatTurn>, ramGbClass: Int): String {
        val maxChars = if (ramGbClass <= 8) MAX_PROMPT_CHARS_8GB else MAX_PROMPT_CHARS_DEFAULT
        val suffix = "Assistant:"
        val chosen = ArrayDeque<String>()
        var usedChars = suffix.length
        for (idx in history.indices.reversed()) {
            val t = history[idx]
            val line = if (t.role == "user") "User: ${t.text}\n" else "Assistant: ${t.text}\n"
            val isLatestTurn = idx == history.lastIndex
            if (isLatestTurn || usedChars + line.length <= maxChars) {
                val boundedLine = if (isLatestTurn && usedChars + line.length > maxChars) {
                    val allowed = (maxChars - usedChars).coerceAtLeast(128)
                    val prefix = if (t.role == "user") "User: " else "Assistant: "
                    val bodyLimit = (allowed - prefix.length - 1).coerceAtLeast(64)
                    "$prefix${t.text.takeLast(bodyLimit)}\n"
                } else {
                    line
                }
                chosen.addFirst(boundedLine)
                usedChars += boundedLine.length
            } else {
                break
            }
        }
        return buildString {
            chosen.forEach(::append)
            append(suffix)
        }
    }

    private fun sendChatPrompt(prompt: String) {
        val state = WorkbenchSessionHolder.uiState
        val model = state.importedModel ?: return
        if (!model.oomAllowed) {
            WorkbenchSessionHolder.updateState {
                it.copy(statusNotice = "Refused by OOM guard: ${model.oomReason}")
            }
            return
        }
        if (!WorkbenchSessionHolder.operationBusy.compareAndSet(false, true)) {
            WorkbenchSessionHolder.updateState {
                it.copy(statusNotice = "Wait for the active worker operation to finish")
            }
            return
        }
        val userTurn = ChatTurn(role = "user", text = prompt)
        val boundedHistory = (state.turns + userTurn).takeLast(MAX_MEMORY_TURNS)
        val promptChain = buildBoundedPromptChain(boundedHistory, state.hardware.ramGbClass)
        val backend = state.selectedBackend
        val controller = WorkbenchSessionHolder.controller(applicationContext)
        WorkbenchSessionHolder.updateState {
            it.copy(
                turns = boundedHistory,
                streamingReply = "",
                isGenerating = true,
                statusNotice = null,
            )
        }

        WorkbenchSessionHolder.workerExecutor.execute {
            val streamBuf = StringBuilder()
            try {
                val res = controller.runChatTurn(model, backend, promptChain) { piece ->
                    streamBuf.append(piece)
                    val snapshotText = streamBuf.toString()
                    WorkbenchSessionHolder.updateState { it.copy(streamingReply = snapshotText) }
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
                WorkbenchSessionHolder.updateState { cur ->
                    cur.copy(
                        turns = (cur.turns + replyTurn).takeLast(MAX_MEMORY_TURNS),
                        streamingReply = "",
                        isGenerating = false,
                        lastBackendUsed = driverName,
                        lastDriverVerified = "Verified: $driverName ${if (driverInfo.isNotBlank()) "· $driverInfo" else ""}".trim(),
                        lastFallbackCount = mockCount,
                        lastTtftMs = ttft,
                        lastDecodeTps = tps,
                    )
                }
            } catch (t: Throwable) {
                WorkbenchSessionHolder.updateState {
                    it.copy(
                        isGenerating = false,
                        streamingReply = "",
                        statusNotice = "Worker error: ${t.message ?: t.javaClass.simpleName}",
                    )
                }
            } finally {
                WorkbenchSessionHolder.operationBusy.set(false)
            }
        }
    }

    private fun runCompareSuite() {
        val state = WorkbenchSessionHolder.uiState
        val model = state.importedModel ?: return
        if (!model.oomAllowed) {
            WorkbenchSessionHolder.updateState {
                it.copy(statusNotice = "Refused by OOM guard: ${model.oomReason}")
            }
            return
        }
        if (!WorkbenchSessionHolder.operationBusy.compareAndSet(false, true)) {
            WorkbenchSessionHolder.updateState {
                it.copy(statusNotice = "Wait for the active worker operation to finish")
            }
            return
        }
        val profile = state.compareProfile
        val includeFp32 = state.includeFp32Check
        val hw = state.hardware
        val controller = WorkbenchSessionHolder.controller(applicationContext)
        WorkbenchSessionHolder.updateState {
            it.copy(
                isComparing = true,
                compareProgress = "Starting ${profile.label} 3-way proof...",
                compareLegs = emptyList(),
                compareFp32Summary = null,
                receiptJson = null,
            )
        }
        WorkbenchSessionHolder.workerExecutor.execute {
            try {
                val res = controller.runCompare(model, profile, includeFp32, hw) { msg ->
                    WorkbenchSessionHolder.updateState { it.copy(compareProgress = msg) }
                }
                WorkbenchSessionHolder.updateState { cur ->
                    val fpvr = res.legs.firstOrNull { it.legId == "freepvr" }
                    cur.copy(
                        isComparing = false,
                        compareProgress = "Completed (${res.validityStatus})",
                        compareLegs = res.legs,
                        compareFp32Summary = res.fp32Summary,
                        receiptJson = res.receiptJson,
                        receiptValidStatus = res.validityStatus,
                        lastDecodeTps = fpvr?.decodeTps ?: cur.lastDecodeTps,
                        lastTtftMs = fpvr?.ttftMs ?: cur.lastTtftMs,
                        lastDriverVerified = fpvr?.let { "Verified: ${it.driverName} · ${it.driverInfo}" } ?: cur.lastDriverVerified,
                    )
                }
            } catch (t: Throwable) {
                WorkbenchSessionHolder.updateState {
                    it.copy(
                        isComparing = false,
                        compareProgress = "Compare failed: ${t.message ?: t.javaClass.simpleName}",
                    )
                }
            } finally {
                WorkbenchSessionHolder.operationBusy.set(false)
            }
        }
    }

    private fun launchAutomatedGate(uri: Uri, label: String) {
        if (!WorkbenchSessionHolder.operationBusy.compareAndSet(false, true)) {
            return
        }
        val appCtx = applicationContext
        WorkbenchSessionHolder.updateState { it.copy(isGateRunning = true) }
        WorkbenchSessionHolder.workerExecutor.execute {
            try {
                val runner = Phase1GateRunner(appCtx) { msg ->
                    WorkbenchSessionHolder.updateState { it.copy(statusNotice = msg) }
                }
                runner.runFromUri(uri, label)
            } finally {
                WorkbenchSessionHolder.updateState { it.copy(isGateRunning = false) }
                WorkbenchSessionHolder.operationBusy.set(false)
            }
        }
    }

    private fun runAutomatedGateAppFiles(modelName: String) {
        if (!WorkbenchSessionHolder.operationBusy.compareAndSet(false, true)) {
            return
        }
        val appCtx = applicationContext
        WorkbenchSessionHolder.updateState { it.copy(isGateRunning = true) }
        WorkbenchSessionHolder.workerExecutor.execute {
            try {
                val runner = Phase1GateRunner(appCtx) { msg ->
                    WorkbenchSessionHolder.updateState { it.copy(statusNotice = msg) }
                }
                runner.run(modelName)
            } finally {
                WorkbenchSessionHolder.updateState { it.copy(isGateRunning = false) }
                WorkbenchSessionHolder.operationBusy.set(false)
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
        WorkbenchSessionHolder.updateState { it.copy(statusNotice = "Copied $label") }
    }

    private fun shareReceiptJson(json: String) {
        val share = Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            putExtra(Intent.EXTRA_SUBJECT, "freesched.bench.v1 receipt")
            putExtra(Intent.EXTRA_TEXT, json)
        }
        startActivity(Intent.createChooser(share, "Export redacted freesched.bench.v1 receipt"))
    }

    companion object {
        private const val DEFAULT_MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
        private const val MAX_MEMORY_TURNS = 16
        private const val MAX_PROMPT_CHARS_8GB = 1200
        private const val MAX_PROMPT_CHARS_DEFAULT = 2800
    }
}
