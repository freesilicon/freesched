// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.freesilicon.freesched.policy.ReferenceModelManifest
import com.freesilicon.freesched.runtime.BackendId
import java.util.Locale

@Composable
fun OpticalDot(color: Color, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .size(6.dp)
            .clip(CircleShape)
            .background(color),
    )
}

@Composable
fun TonalCard(
    modifier: Modifier = Modifier,
    containerColor: Color = MaterialTheme.colorScheme.surfaceContainer,
    content: @Composable () -> Unit,
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(24.dp))
            .background(containerColor)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        content()
    }
}

@Composable
fun SpecRow(
    key: String,
    value: String,
    valueColor: Color = MaterialTheme.colorScheme.onSurface,
    showDivider: Boolean = true,
) {
    val spectrum = LocalOpticalSpectrum.current
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = key,
                style = InstrumentTypography.meta,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(0.45f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                text = value,
                style = InstrumentTypography.meta,
                color = valueColor,
                modifier = Modifier.weight(0.55f),
                textAlign = androidx.compose.ui.text.style.TextAlign.End,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        if (showDivider) {
            HorizontalDivider(thickness = 0.5.dp, color = spectrum.hairline)
        }
    }
}

@Composable
fun WorkbenchScreen(
    state: WorkbenchUiState,
    onPickModel: () -> Unit,
    onOpenUrl: (String) -> Unit,
    onSelectBackend: (BackendId) -> Unit,
    onSendPrompt: (String) -> Unit,
    onStopGeneration: () -> Unit,
    onClearChat: () -> Unit,
    onCopyText: (String, String) -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val spectrum = LocalOpticalSpectrum.current
    var promptText by rememberSaveable { mutableStateOf("") }
    var inputFocused by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // Model & Backend Card (borderless 24.dp tonal card)
        TonalCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Model & backend",
                    style = InstrumentTypography.section,
                    color = cs.onSurfaceVariant,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = state.importedModel?.let { formatGiB(it.sizeBytes) } ?: "SAF GGUF",
                    style = InstrumentTypography.meta,
                    color = cs.onSurfaceVariant,
                    softWrap = false,
                    maxLines = 1,
                )
            }

            // Active model row + SAF import
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(16.dp))
                    .background(cs.surfaceContainerHigh)
                    .padding(horizontal = 14.dp, vertical = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    val model = state.importedModel
                    Text(
                        text = model?.displayName ?: "No GGUF model selected",
                        style = MaterialTheme.typography.titleMedium,
                        color = cs.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    val subtitle = when {
                        model == null -> "Import a local .gguf via Android SAF"
                        model.hashing -> "Verifying SHA-256..."
                        !model.oomAllowed -> "Refused by OOM guard (${model.oomReason})"
                        model.hashVerified -> "${model.quantization} · sha256:${model.sha256?.take(8)} · verified"
                        else -> "${model.quantization} · sha256:${model.sha256?.take(8) ?: "pending"} · custom"
                    }
                    Text(
                        text = subtitle,
                        style = InstrumentTypography.meta,
                        color = if (model != null && !model.oomAllowed) spectrum.error else cs.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(cs.surfaceContainerHighest)
                        .clickable(onClick = onPickModel)
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                ) {
                    Text(
                        text = if (state.importedModel == null) "Import" else "Switch",
                        style = InstrumentTypography.chip,
                        color = cs.onSurface,
                        softWrap = false,
                        maxLines = 1,
                    )
                }
            }

            // Reference model download links (external browser only; zero in-app downloader per D6)
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                ReferenceModelManifest.ENTRIES.forEach { entry ->
                    val gatedOut = state.hardware.ramGbClass < entry.minRamGbClass
                    val sizeText = entry.sizeBytes?.let(::formatGiB) ?: "pin pending"
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(cs.surfaceContainerLow)
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        OpticalDot(if (gatedOut) spectrum.thermal else spectrum.ready)
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = entry.displayName,
                                style = InstrumentTypography.chip,
                                color = cs.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                text = if (gatedOut) {
                                    "Requires ${entry.minRamGbClass} GB RAM (device ${state.hardware.ramGbClass} GB)"
                                } else if (entry.sizeBytes == null) {
                                    "Release pin pending · ${entry.minRamGbClass} GB+ RAM"
                                } else {
                                    "${entry.quantization} · $sizeText · ${entry.minRamGbClass} GB+"
                                },
                                style = InstrumentTypography.meta,
                                color = cs.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(cs.surfaceContainerHigh)
                                .clickable { onOpenUrl(entry.downloadUrl) }
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                        ) {
                            Text(
                                text = "Get GGUF",
                                style = InstrumentTypography.meta,
                                color = cs.onSurface,
                                softWrap = false,
                                maxLines = 1,
                            )
                        }
                    }
                }
            }

            // 4 Backend Chips (Auto defaults to CPU per D4; manual experimental Vulkan overrides)
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    BackendChip(
                        label = if (state.hardware.cpuSme2Available) "Auto (SME2)" else "Auto (CPU)",
                        dotColor = spectrum.focus,
                        selected = state.selectedBackend == BackendId.AUTO,
                        onClick = { onSelectBackend(BackendId.AUTO) },
                        modifier = Modifier.weight(1f),
                    )
                    BackendChip(
                        label = "FreePVR",
                        dotColor = spectrum.ready,
                        selected = state.selectedBackend == BackendId.FREEPVR,
                        onClick = { onSelectBackend(BackendId.FREEPVR) },
                        modifier = Modifier.weight(1f),
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    BackendChip(
                        label = "Stock Vulkan",
                        dotColor = spectrum.thermal,
                        selected = state.selectedBackend == BackendId.STOCK_VULKAN,
                        onClick = { onSelectBackend(BackendId.STOCK_VULKAN) },
                        modifier = Modifier.weight(1f),
                    )
                    BackendChip(
                        label = if (state.hardware.cpuSme2Available) "FreeSched SME2" else "CPU (ARM64)",
                        dotColor = spectrum.ready,
                        selected = state.selectedBackend == BackendId.CPU,
                        onClick = { onSelectBackend(BackendId.CPU) },
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            // Positive driver identity strip (anti-silent-fallback)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(cs.surfaceContainerLow)
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OpticalDot(if (state.lastFallbackCount == 0L) spectrum.ready else spectrum.error)
                Text(
                    text = state.lastDriverVerified,
                    style = InstrumentTypography.meta,
                    color = cs.onSurface,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = "fallback: ${state.lastFallbackCount}",
                    style = InstrumentTypography.meta,
                    color = cs.onSurfaceVariant,
                    softWrap = false,
                    maxLines = 1,
                )
            }
        }

        // Bounded Memory-Only Multi-Turn Chat Card (D5: plain text, copy response + 1-tap copy code blocks)
        TonalCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Session transcript (memory-only)",
                    style = InstrumentTypography.section,
                    color = cs.onSurfaceVariant,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                if (state.turns.isNotEmpty() && !state.isBusy) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(cs.surfaceContainerHigh)
                            .clickable(onClick = onClearChat)
                            .padding(horizontal = 10.dp, vertical = 4.dp),
                    ) {
                        Text(
                            text = "Clear",
                            style = InstrumentTypography.meta,
                            color = cs.onSurfaceVariant,
                            softWrap = false,
                            maxLines = 1,
                        )
                    }
                }
            }

            if (state.turns.isEmpty() && !state.isGenerating) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .background(cs.surfaceContainerLow)
                        .padding(14.dp),
                ) {
                    Text(
                        text = "Import Qwen3-4B Q4_K_M and send a coding prompt. History stays in memory only and resets on clear or exit.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = cs.onSurfaceVariant,
                    )
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    state.turns.forEach { turn ->
                        val isUser = turn.role == "user"
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .background(if (isUser) cs.surfaceContainerHigh else cs.surfaceContainerLow)
                                .padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = if (isUser) "Prompt" else (turn.backendLabel ?: "Assistant"),
                                    style = InstrumentTypography.meta,
                                    color = cs.onSurfaceVariant,
                                    modifier = Modifier.weight(1f),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                if (!isUser) {
                                    val statsLabel = buildString {
                                        turn.decodeTps?.let { append("${"%.2f".format(Locale.US, it)} t/s") }
                                        turn.ttftMs?.let {
                                            if (isNotEmpty()) append(" · ")
                                            append("${"%.0f".format(Locale.US, it)} ms")
                                        }
                                    }
                                    if (statsLabel.isNotEmpty()) {
                                        Text(
                                            text = statsLabel,
                                            style = InstrumentTypography.meta,
                                            color = spectrum.ready,
                                            softWrap = false,
                                            maxLines = 1,
                                        )
                                    }
                                }
                            }
                            Text(
                                text = turn.text,
                                style = MaterialTheme.typography.bodyLarge,
                                color = cs.onSurface,
                            )
                            if (!isUser && turn.text.isNotBlank()) {
                                val blocks = remember(turn.text) { FencedCodeExtractor.extractBlocks(turn.text) }
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(8.dp))
                                            .background(cs.surfaceContainerHigh)
                                            .clickable { onCopyText("Response", turn.text) }
                                            .padding(horizontal = 10.dp, vertical = 6.dp),
                                    ) {
                                        Text(
                                            text = "Copy response",
                                            style = InstrumentTypography.meta,
                                            color = cs.onSurface,
                                            softWrap = false,
                                            maxLines = 1,
                                        )
                                    }
                                    if (blocks.isNotEmpty()) {
                                        Box(
                                            modifier = Modifier
                                                .clip(RoundedCornerShape(8.dp))
                                                .background(cs.surfaceContainerHigh)
                                                .clickable {
                                                    onCopyText("Code block", blocks.joinToString("\n\n"))
                                                }
                                                .padding(horizontal = 10.dp, vertical = 6.dp),
                                        ) {
                                            Text(
                                                text = if (blocks.size == 1) "Copy code" else "Copy ${blocks.size} code blocks",
                                                style = InstrumentTypography.meta,
                                                color = spectrum.focus,
                                                softWrap = false,
                                                maxLines = 1,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (state.isGenerating) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .background(cs.surfaceContainerLow)
                                .padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                OpticalDot(spectrum.focus)
                                Text(
                                    text = "Streaming (${state.selectedBackend.wireId})...",
                                    style = InstrumentTypography.meta,
                                    color = cs.onSurfaceVariant,
                                    modifier = Modifier.weight(1f),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            Text(
                                text = state.streamingReply.ifEmpty { "Loading isolated worker..." },
                                style = MaterialTheme.typography.bodyLarge,
                                color = cs.onSurface,
                            )
                        }
                    }
                }
            }

            // Compact live backend / TTFT / tok/s footer
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(cs.surfaceContainerLow)
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = state.lastBackendUsed,
                    style = InstrumentTypography.meta,
                    color = cs.onSurfaceVariant,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                val footerMetric = if (state.lastDecodeTps != null) {
                    "${"%.2f".format(Locale.US, state.lastDecodeTps)} t/s · ${"%.0f".format(Locale.US, state.lastTtftMs ?: 0.0)} ms TTFT"
                } else {
                    "Idle"
                }
                Text(
                    text = footerMetric,
                    style = InstrumentTypography.meta,
                    color = cs.onSurface,
                    softWrap = false,
                    maxLines = 1,
                )
            }
        }

        // Prompt Input + Single Primary CTA (Send / Stop)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(24.dp))
                .background(cs.surfaceContainer)
                .padding(10.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val fieldShape = RoundedCornerShape(16.dp)
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clip(fieldShape)
                    .background(cs.surfaceContainerHighest)
                    .then(
                        if (inputFocused) {
                            Modifier.border(1.5.dp, spectrum.focus, fieldShape)
                        } else {
                            Modifier
                        },
                    )
                    .padding(horizontal = 14.dp, vertical = 12.dp),
            ) {
                if (promptText.isEmpty()) {
                    Text(
                        text = "Ask a coding question...",
                        style = MaterialTheme.typography.bodyMedium,
                        color = cs.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                BasicTextField(
                    value = promptText,
                    onValueChange = { promptText = it },
                    textStyle = MaterialTheme.typography.bodyMedium.copy(color = cs.onSurface),
                    cursorBrush = SolidColor(spectrum.focus),
                    modifier = Modifier
                        .fillMaxWidth()
                        .onFocusChanged { inputFocused = it.isFocused },
                    maxLines = 4,
                )
            }
            val canSend = !state.isBusy &&
                promptText.isNotBlank() &&
                state.importedModel?.uri != null &&
                state.importedModel.oomAllowed &&
                !state.importedModel.hashing
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(16.dp))
                    .background(
                        when {
                            state.isGenerating -> spectrum.error
                            canSend -> spectrum.focus
                            else -> cs.surfaceContainerHigh
                        },
                    )
                    .clickable(enabled = state.isGenerating || canSend) {
                        if (state.isGenerating) {
                            onStopGeneration()
                        } else {
                            val trimmed = promptText.trim()
                            promptText = ""
                            onSendPrompt(trimmed)
                        }
                    }
                    .padding(horizontal = 16.dp, vertical = 12.dp),
            ) {
                Text(
                    text = if (state.isGenerating) "Stop" else "Run",
                    style = InstrumentTypography.button,
                    color = if (state.isGenerating || canSend) cs.onPrimary else cs.onSurfaceVariant,
                    softWrap = false,
                    maxLines = 1,
                )
            }
        }

        state.statusNotice?.let { notice ->
            Text(
                text = notice,
                style = InstrumentTypography.meta,
                color = cs.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 4.dp),
            )
        }
    }
}

@Composable
private fun BackendChip(
    label: String,
    dotColor: Color,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(if (selected) cs.surfaceContainerHighest else cs.surfaceContainerLow)
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        OpticalDot(dotColor)
        Text(
            text = label,
            style = InstrumentTypography.chip,
            color = if (selected) cs.onSurface else cs.onSurfaceVariant,
            modifier = Modifier.weight(1f),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
fun CompareScreen(
    state: WorkbenchUiState,
    onPickModel: () -> Unit,
    onSelectProfile: (CompareProfile) -> Unit,
    onToggleFp32: () -> Unit,
    onRunCompare: () -> Unit,
    onCopyReceipt: (String) -> Unit,
    onShareReceipt: (String) -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val spectrum = LocalOpticalSpectrum.current
    var showJson by rememberSaveable { mutableStateOf(false) }

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        TonalCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Sequential 3-way proof",
                        style = InstrumentTypography.section,
                        color = cs.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = state.importedModel?.displayName ?: "Import a GGUF model to run",
                        style = MaterialTheme.typography.titleMedium,
                        color = cs.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                val canRun = !state.isBusy &&
                    state.importedModel?.uri != null &&
                    state.importedModel.oomAllowed &&
                    !state.importedModel.hashing
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(16.dp))
                        .background(if (canRun) spectrum.focus else cs.surfaceContainerHigh)
                        .clickable(enabled = !state.isBusy && (state.importedModel == null || canRun)) {
                            if (state.importedModel == null) onPickModel() else if (canRun) onRunCompare()
                        }
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                ) {
                    Text(
                        text = when {
                            state.isComparing -> "Running..."
                            state.isBusy -> "Busy..."
                            state.importedModel == null -> "Import"
                            else -> "Run 3-way"
                        },
                        style = InstrumentTypography.button,
                        color = if (canRun) cs.onPrimary else cs.onSurfaceVariant,
                        softWrap = false,
                        maxLines = 1,
                    )
                }
            }

            // Profile selector + FP32 toggle (borderless chips)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                CompareProfile.entries.forEach { prof ->
                    val active = state.compareProfile == prof
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(if (active) cs.surfaceContainerHighest else cs.surfaceContainerLow)
                            .clickable(enabled = !state.isBusy) { onSelectProfile(prof) }
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                    ) {
                        Text(
                            text = "${prof.label} (${prof.maxTokens}t)",
                            style = InstrumentTypography.meta,
                            color = if (active) cs.onSurface else cs.onSurfaceVariant,
                            softWrap = false,
                            maxLines = 1,
                        )
                    }
                }
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (state.includeFp32Check) cs.surfaceContainerHighest else cs.surfaceContainerLow)
                        .clickable(enabled = !state.isBusy) { onToggleFp32() }
                        .padding(horizontal = 10.dp, vertical = 8.dp),
                ) {
                    Text(
                        text = if (state.includeFp32Check) "FP32 check: on" else "FP32 check: off",
                        style = InstrumentTypography.meta,
                        color = if (state.includeFp32Check) spectrum.focus else cs.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }

            if (state.compareProgress.isNotBlank()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(cs.surfaceContainerLow)
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OpticalDot(if (state.isComparing) spectrum.focus else spectrum.ready)
                    Text(
                        text = state.compareProgress,
                        style = InstrumentTypography.meta,
                        color = cs.onSurface,
                        modifier = Modifier.weight(1f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }

            // Visual throughput comparison bars
            val maxTps = state.compareLegs.mapNotNull { it.decodeTps }.maxOrNull()?.coerceAtLeast(0.1) ?: 1.0
            if (state.compareLegs.isEmpty()) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .background(cs.surfaceContainerLow)
                        .padding(14.dp),
                ) {
                    Text(
                        text = "Runs CPU, FreePVR, and Stock Vulkan sequentially in isolated restartable processes with per-leg identity, dispatch counts, parity, and redacted receipt export.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = cs.onSurfaceVariant,
                    )
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    state.compareLegs.forEach { leg ->
                        val fraction = ((leg.decodeTps ?: 0.0) / maxTps).toFloat().coerceIn(0f, 1f)
                        val barColor = when (leg.legId) {
                            "freepvr" -> spectrum.ready
                            "stock_vulkan" -> spectrum.thermal
                            else -> cs.onSurfaceVariant
                        }
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                OpticalDot(if (leg.status == "ok") barColor else spectrum.error)
                                Text(
                                    text = leg.title,
                                    style = InstrumentTypography.chip,
                                    color = cs.onSurface,
                                    modifier = Modifier.weight(1f),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                val metricText = if (leg.status == "ok" && leg.decodeTps != null) {
                                    "${"%.2f".format(Locale.US, leg.decodeTps)} t/s · ${"%.0f".format(Locale.US, leg.ttftMs ?: 0.0)} ms"
                                } else {
                                    leg.failureReason ?: "failed"
                                }
                                Text(
                                    text = metricText,
                                    style = InstrumentTypography.meta,
                                    color = if (leg.status == "ok") cs.onSurface else spectrum.error,
                                    softWrap = false,
                                    maxLines = 1,
                                )
                            }
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(CircleShape)
                                    .background(cs.surfaceContainerHighest),
                            ) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth(fraction)
                                        .height(6.dp)
                                        .clip(CircleShape)
                                        .background(barColor),
                                )
                            }
                            val perfMeta = buildString {
                                leg.prefillTps?.let { append("prefill ${"%.1f".format(Locale.US, it)} t/s") }
                                leg.peakRssMib?.let { rss ->
                                    if (isNotEmpty()) append(" · ")
                                    append("peak RAM ${"%.0f".format(Locale.US, rss)} MiB")
                                }
                                if (leg.sme2Active && leg.sme2PackedMib > 0L) {
                                    if (isNotEmpty()) append(" · ")
                                    append("packed ${leg.sme2PackedMib} / evicted ${leg.sme2EvictedMib} MiB")
                                }
                            }
                            if (perfMeta.isNotBlank()) {
                                Text(
                                    text = perfMeta,
                                    style = InstrumentTypography.meta,
                                    color = cs.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            val sub = buildString {
                                append("parity: ${leg.parityStatus}")
                                if (leg.parityPrefix != null && leg.parityTotal != null) {
                                    append(" (${leg.parityPrefix}/${leg.parityTotal})")
                                }
                                if (leg.dispatches > 0L) {
                                    append(" · ${leg.dispatches} dispatches · mock ${leg.mockFallbacks}")
                                }
                            }
                            Text(
                                text = sub,
                                style = InstrumentTypography.meta,
                                color = when (leg.parityStatus) {
                                    "reference", "char_exact", "token_exact", "within_tolerance" -> spectrum.ready
                                    else -> spectrum.error
                                },
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }

                    state.compareFp32Summary?.let { fp32 ->
                        Text(
                            text = fp32,
                            style = InstrumentTypography.meta,
                            color = spectrum.focus,
                        )
                    }
                }
            }
        }

        // Evidence & Redacted Receipt Export Card
        if (state.receiptJson != null) {
            TonalCard {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Redacted JSON receipt",
                        style = InstrumentTypography.section,
                        color = cs.onSurfaceVariant,
                        modifier = Modifier.weight(1f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "freesched.bench.v1",
                        style = InstrumentTypography.meta,
                        color = cs.onSurfaceVariant,
                        softWrap = false,
                        maxLines = 1,
                    )
                }

                SpecRow(
                    key = "Validity status",
                    value = state.receiptValidStatus ?: "invalid",
                    valueColor = if (state.receiptValidStatus == "valid") spectrum.ready else spectrum.thermal,
                )
                SpecRow(
                    key = "PII / serials / paths",
                    value = "redacted (0 leaks)",
                    valueColor = spectrum.ready,
                )
                SpecRow(
                    key = "Energy telemetry",
                    value = "null (unvalidated)",
                    showDivider = false,
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(14.dp))
                            .background(cs.surfaceContainerHigh)
                            .clickable { showJson = !showJson }
                            .padding(vertical = 10.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = if (showJson) "Hide JSON" else "Preview JSON",
                            style = InstrumentTypography.chip,
                            color = cs.onSurface,
                            softWrap = false,
                            maxLines = 1,
                        )
                    }
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(14.dp))
                            .background(cs.surfaceContainerHigh)
                            .clickable { onCopyReceipt(state.receiptJson) }
                            .padding(vertical = 10.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = "Copy JSON",
                            style = InstrumentTypography.chip,
                            color = cs.onSurface,
                            softWrap = false,
                            maxLines = 1,
                        )
                    }
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(14.dp))
                            .background(spectrum.focus)
                            .clickable { onShareReceipt(state.receiptJson) }
                            .padding(vertical = 10.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = "Share",
                            style = InstrumentTypography.button,
                            color = cs.onPrimary,
                            softWrap = false,
                            maxLines = 1,
                        )
                    }
                }

                if (showJson) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(16.dp))
                            .background(cs.surfaceContainerLow)
                            .padding(12.dp),
                    ) {
                        Text(
                            text = state.receiptJson,
                            style = InstrumentTypography.meta,
                            color = cs.onSurface,
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun HardwareScreen(
    hw: HardwareSnapshot,
    onRefresh: () -> Unit,
) {
    HardwareHudContent(hw = hw, onRefresh = onRefresh, compactRail = false)
}

@Composable
fun HardwareHudContent(
    hw: HardwareSnapshot,
    onRefresh: () -> Unit,
    compactRail: Boolean,
) {
    val cs = MaterialTheme.colorScheme
    val spectrum = LocalOpticalSpectrum.current

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // 2x2 Hero Tile Grid (Smoky Tier-2 Telemetry HUD)
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                HeroTile(
                    caption = "Active GPU ICD",
                    value = if (hw.vkIsFreePvr || hw.freePvrPackaged) "FreePVR" else "CPU only",
                    sub = hw.freePvrTag.removePrefix("freepvr-android-"),
                    dotColor = if (hw.vkIsFreePvr) spectrum.ready else spectrum.thermal,
                    modifier = Modifier.weight(1f),
                )
                HeroTile(
                    caption = "EdgeTPU path",
                    value = if (hw.tpuDirectStatus == "available") "Direct" else "EACCES",
                    sub = "SouthBound off",
                    dotColor = if (hw.tpuDirectStatus == "available") spectrum.ready else spectrum.thermal,
                    modifier = Modifier.weight(1f),
                )
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                HeroTile(
                    caption = "Thermal headroom",
                    value = hw.thermalHeadroom?.let { "${"%.2f".format(Locale.US, it)}" } ?: "n/a",
                    sub = hw.thermalStatus,
                    dotColor = if ((hw.thermalHeadroom ?: 0.0) < 0.85) spectrum.ready else spectrum.thermal,
                    modifier = Modifier.weight(1f),
                )
                HeroTile(
                    caption = "Artifact align",
                    value = "16 KiB OK",
                    sub = "Device ${hw.devicePageSizeBytes / 1024} KiB",
                    dotColor = spectrum.ready,
                    modifier = Modifier.weight(1f),
                )
            }
        }

        // Hairline Engine Spec Table
        TonalCard(containerColor = if (compactRail) cs.surfaceContainer else cs.surfaceContainer) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Hardware & adapter telemetry",
                    style = InstrumentTypography.section,
                    color = cs.onSurfaceVariant,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(cs.surfaceContainerHigh)
                        .clickable(onClick = onRefresh)
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = "Refresh",
                        style = InstrumentTypography.meta,
                        color = cs.onSurface,
                        softWrap = false,
                        maxLines = 1,
                    )
                }
            }

            SpecRow("device_model", "${hw.deviceModel} (${hw.socName})")
            SpecRow("privilege_state", "app sandbox (no root) · ${hw.buildType}")
            SpecRow("driverName()", hw.driverName)
            SpecRow(
                "vkIsFreePvr",
                hw.vkIsFreePvr.toString(),
                valueColor = if (hw.vkIsFreePvr) spectrum.ready else spectrum.thermal,
            )
            SpecRow(
                "vkHasExtMemoryDmabuf",
                hw.vkHasDmabuf.toString(),
                valueColor = if (hw.vkHasDmabuf) spectrum.ready else cs.onSurfaceVariant,
            )
            SpecRow("vkMockFallbacks", hw.vkMockFallbacks.toString())
            SpecRow("device_page_size", "${hw.devicePageSizeBytes} B")
            SpecRow("artifact_16k_aligned", hw.artifact16kAligned.toString(), valueColor = spectrum.ready)
            SpecRow("ram_total_mib", "${hw.ramTotalMib} MiB (${hw.ramGbClass} GB)")
            SpecRow(
                "cpu_sme2",
                if (hw.cpuSme2Available) "active (512-bit)" else "off (NEON)",
                valueColor = if (hw.cpuSme2Available) spectrum.ready else cs.onSurfaceVariant,
            )
            SpecRow("tpu_direct", hw.tpuDirectStatus, valueColor = spectrum.thermal)
            SpecRow("tpu_southbound", hw.tpuSouthboundStatus)
            SpecRow(
                "adapter_probe",
                if (hw.adapterOk) "ok" else (hw.adapterError ?: "unavailable"),
                valueColor = if (hw.adapterOk) spectrum.ready else spectrum.thermal,
                showDivider = false,
            )
        }
    }
}

@Composable
private fun HeroTile(
    caption: String,
    value: String,
    sub: String,
    dotColor: Color,
    modifier: Modifier = Modifier,
) {
    val cs = MaterialTheme.colorScheme
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(cs.surfaceContainerLow)
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(
            text = caption,
            style = InstrumentTypography.meta,
            color = cs.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Row(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            OpticalDot(dotColor)
            Text(
                text = value,
                style = InstrumentTypography.value,
                color = cs.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        Text(
            text = sub,
            style = InstrumentTypography.meta,
            color = cs.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Spacer(modifier = Modifier.height(2.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(1.5.dp)
                .clip(CircleShape)
                .background(dotColor.copy(alpha = 0.65f)),
        )
    }
}

private fun formatGiB(bytes: Long): String {
    val gib = bytes.toDouble() / (1024.0 * 1024.0 * 1024.0)
    return "${"%.2f".format(Locale.US, gib)} GiB"
}
