// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.ui

import android.provider.Settings
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.freesilicon.freesched.runtime.BackendId
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun WorkbenchApp(
    state: WorkbenchUiState,
    onPickModel: () -> Unit,
    onOpenUrl: (String) -> Unit,
    onSelectBackend: (BackendId) -> Unit,
    onSendPrompt: (String) -> Unit,
    onStopGeneration: () -> Unit,
    onClearChat: () -> Unit,
    onCopyText: (String, String) -> Unit,
    onSelectProfile: (CompareProfile) -> Unit,
    onToggleFp32: () -> Unit,
    onRunCompare: () -> Unit,
    onShareReceipt: (String) -> Unit,
    onRefreshHardware: () -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val spectrum = LocalOpticalSpectrum.current
    val haptic = LocalHapticFeedback.current
    val context = LocalContext.current

    var activeTabName by rememberSaveable { mutableStateOf(WorkbenchTab.WORKBENCH.name) }
    val activeTab = remember(activeTabName) { WorkbenchTab.valueOf(activeTabName) }
    var inspectorOpen by rememberSaveable { mutableStateOf(false) }

    val reducedMotion = remember(context) {
        try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
        } catch (_: Exception) {
            false
        }
    }

    val listState = rememberLazyListState()
    val showStickyOverlay by remember {
        derivedStateOf { listState.firstVisibleItemIndex > 0 }
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(cs.background)
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        val isExpanded = maxWidth >= 600.dp
        val primaryWeightTarget = if (isExpanded && inspectorOpen) 0.65f else 1f
        val primaryWeight by animateFloatAsState(
            targetValue = primaryWeightTarget,
            animationSpec = spring(
                dampingRatio = Spring.DampingRatioNoBouncy,
                stiffness = Spring.StiffnessMediumLow,
            ),
            label = "splitWeight",
        )
        val effectiveWeight = if (reducedMotion) primaryWeightTarget else primaryWeight

        Row(modifier = Modifier.fillMaxSize()) {
            // Primary Pane (centered 680.dp measure when solo on expanded; 65% split when HUD open)
            Box(
                modifier = Modifier
                    .weight(effectiveWeight)
                    .fillMaxHeight(),
                contentAlignment = Alignment.TopCenter,
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .widthIn(max = if (isExpanded && !inspectorOpen) 680.dp else 900.dp),
                ) {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp),
                    ) {
                        // Scroll-away top chrome + Tier-1 Glanceable Telemetry Pill
                        item(key = "header") {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = "FreeSched Workbench",
                                        style = MaterialTheme.typography.headlineSmall,
                                        color = cs.onBackground,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                    Text(
                                        text = "unrooted · ${state.hardware.buildType} · 16 KiB aligned",
                                        style = InstrumentTypography.meta,
                                        color = cs.onSurfaceVariant,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                                // Tier-1 Glanceable HUD Pill
                                val pillMetric = state.lastDecodeTps?.let {
                                    "${state.selectedBackend.wireId} · ${"%.1f".format(Locale.US, it)} t/s"
                                } ?: if (state.hardware.freePvrPackaged) {
                                    "FreePVR · ready"
                                } else {
                                    "CPU · ready"
                                }
                                Row(
                                    modifier = Modifier
                                        .clip(CircleShape)
                                        .background(cs.surfaceContainerHigh)
                                        .clickable {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            inspectorOpen = !inspectorOpen
                                        }
                                        .padding(horizontal = 12.dp, vertical = 8.dp),
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    OpticalDot(if (state.hardware.vkIsFreePvr || state.hardware.freePvrPackaged) spectrum.ready else spectrum.thermal)
                                    Text(
                                        text = pillMetric,
                                        style = InstrumentTypography.meta,
                                        color = cs.onSurface,
                                        softWrap = false,
                                        maxLines = 1,
                                    )
                                }
                            }
                        }

                        // Inline Borderless Capsule Mode Switcher
                        item(key = "switcher") {
                            ModeCapsuleSwitcher(
                                activeTab = activeTab,
                                onSelect = { tab ->
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    activeTabName = tab.name
                                },
                            )
                        }

                        // Active Screen Content
                        item(key = "content_${activeTab.name}") {
                            when (activeTab) {
                                WorkbenchTab.WORKBENCH -> WorkbenchScreen(
                                    state = state,
                                    onPickModel = onPickModel,
                                    onOpenUrl = onOpenUrl,
                                    onSelectBackend = onSelectBackend,
                                    onSendPrompt = onSendPrompt,
                                    onStopGeneration = onStopGeneration,
                                    onClearChat = onClearChat,
                                    onCopyText = onCopyText,
                                )
                                WorkbenchTab.COMPARE -> CompareScreen(
                                    state = state,
                                    onPickModel = onPickModel,
                                    onSelectProfile = onSelectProfile,
                                    onToggleFp32 = onToggleFp32,
                                    onRunCompare = onRunCompare,
                                    onCopyReceipt = { json -> onCopyText("freesched.bench.v1 receipt", json) },
                                    onShareReceipt = onShareReceipt,
                                )
                                WorkbenchTab.HARDWARE -> HardwareScreen(
                                    hw = state.hardware,
                                    onRefresh = onRefreshHardware,
                                )
                            }
                        }
                    }

                    // Sticky Overlay Fallback when top chrome scrolls off-screen
                    if (showStickyOverlay) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(
                                    Brush.verticalGradient(
                                        colors = listOf(cs.background, cs.background.copy(alpha = 0.92f), Color.Transparent),
                                    ),
                                )
                                .padding(horizontal = 16.dp, vertical = 8.dp),
                        ) {
                            ModeCapsuleSwitcher(
                                activeTab = activeTab,
                                onSelect = { tab ->
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    activeTabName = tab.name
                                },
                            )
                        }
                    }
                }
            }

            // Expanded (>= 600.dp) 35% Docked Hardware HUD Split Rail
            if (isExpanded && inspectorOpen) {
                LazyColumn(
                    modifier = Modifier
                        .weight(0.35f)
                        .fillMaxHeight()
                        .background(cs.surfaceContainerLow),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    item {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Live hardware rail",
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
                                    .clickable { inspectorOpen = false }
                                    .padding(horizontal = 10.dp, vertical = 4.dp),
                            ) {
                                Text(
                                    text = "Close",
                                    style = InstrumentTypography.meta,
                                    color = cs.onSurface,
                                    softWrap = false,
                                    maxLines = 1,
                                )
                            }
                        }
                    }
                    item {
                        HardwareHudContent(
                            hw = state.hardware,
                            onRefresh = onRefreshHardware,
                            compactRail = true,
                        )
                    }
                }
            }
        }

        // Compact (< 600.dp) Borderless 24.dp Tonal ModalBottomSheet for Tier-2 HUD
        if (!isExpanded && inspectorOpen) {
            val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
            ModalBottomSheet(
                onDismissRequest = { inspectorOpen = false },
                sheetState = sheetState,
                shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
                containerColor = cs.surfaceContainer,
                scrimColor = Color.Black.copy(alpha = 0.32f),
            ) {
                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp)
                        .navigationBarsPadding(),
                    contentPadding = PaddingValues(bottom = 24.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    item {
                        Text(
                            text = "Hardware & driver inspector",
                            style = MaterialTheme.typography.titleMedium,
                            color = cs.onSurface,
                        )
                    }
                    item {
                        HardwareHudContent(
                            hw = state.hardware,
                            onRefresh = onRefreshHardware,
                            compactRail = true,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ModeCapsuleSwitcher(
    activeTab: WorkbenchTab,
    onSelect: (WorkbenchTab) -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(CircleShape)
            .background(cs.surfaceContainerHigh)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        WorkbenchTab.entries.forEach { tab ->
            val selected = tab == activeTab
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clip(CircleShape)
                    .background(if (selected) cs.surfaceContainerHighest else Color.Transparent)
                    .clickable { onSelect(tab) }
                    .padding(vertical = 8.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = tab.label,
                    style = InstrumentTypography.chip,
                    color = if (selected) cs.onSurface else cs.onSurfaceVariant,
                    softWrap = false,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}
