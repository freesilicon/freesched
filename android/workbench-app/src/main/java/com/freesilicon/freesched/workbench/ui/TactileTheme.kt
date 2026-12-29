// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.ui

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cbrt
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin

// Obsidian Stone (Dark)
private val ObsidianBackground = Color(0xFF0E0F12)
private val ObsidianSurfaceLow = Color(0xFF14161A)
private val ObsidianSurface = Color(0xFF1B1E24)
private val ObsidianSurfaceHigh = Color(0xFF23272F)
private val ObsidianSurfaceHighest = Color(0xFF2D323C)
private val ObsidianInkPrimary = Color(0xFFF2F3F5)
private val ObsidianInkSecondary = Color(0xFF9BA1AE)

// Warm Alabaster (Light)
private val AlabasterBackground = Color(0xFFF7F7F5)
private val AlabasterSurfaceLow = Color(0xFFF1F1EE)
private val AlabasterSurface = Color(0xFFEAEAE6)
private val AlabasterSurfaceHigh = Color(0xFFE0E0DA)
private val AlabasterSurfaceHighest = Color(0xFFD6D6CE)
private val AlabasterInkPrimary = Color(0xFF14161A)
private val AlabasterInkSecondary = Color(0xFF5A606D)

// Mineral Optical Triad
private val DarkFocusSlateCobalt = Color(0xFF7B9ED9)
private val LightFocusSlateCobalt = Color(0xFF335C99)
private val DarkReadySageEmerald = Color(0xFF5BB98C)
private val LightReadySageEmerald = Color(0xFF228B5B)
private val DarkThermalWarmQuartz = Color(0xFFD99B52)
private val LightThermalWarmQuartz = Color(0xFFB46924)
private val DarkErrorMutedCoral = Color(0xFFE06C75)
private val LightErrorMutedCoral = Color(0xFFC93B47)

private val ObsidianColorScheme = darkColorScheme(
    primary = DarkFocusSlateCobalt,
    onPrimary = ObsidianBackground,
    primaryContainer = Color(0xFF223454),
    onPrimaryContainer = Color(0xFFD8E5FA),
    secondary = ObsidianInkSecondary,
    onSecondary = ObsidianBackground,
    tertiary = Color(0xFF8C94A8),
    background = ObsidianBackground,
    onBackground = ObsidianInkPrimary,
    surface = ObsidianSurface,
    onSurface = ObsidianInkPrimary,
    surfaceVariant = ObsidianSurfaceHigh,
    onSurfaceVariant = ObsidianInkSecondary,
    surfaceContainerLowest = ObsidianBackground,
    surfaceContainerLow = ObsidianSurfaceLow,
    surfaceContainer = ObsidianSurface,
    surfaceContainerHigh = ObsidianSurfaceHigh,
    surfaceContainerHighest = ObsidianSurfaceHighest,
    outlineVariant = ObsidianSurfaceHighest,
    error = DarkErrorMutedCoral,
    onError = ObsidianBackground,
)

private val AlabasterColorScheme = lightColorScheme(
    primary = LightFocusSlateCobalt,
    onPrimary = AlabasterBackground,
    primaryContainer = Color(0xFFDCE6F7),
    onPrimaryContainer = Color(0xFF162C52),
    secondary = AlabasterInkSecondary,
    onSecondary = AlabasterBackground,
    tertiary = Color(0xFF5E6678),
    background = AlabasterBackground,
    onBackground = AlabasterInkPrimary,
    surface = AlabasterSurface,
    onSurface = AlabasterInkPrimary,
    surfaceVariant = AlabasterSurfaceHigh,
    onSurfaceVariant = AlabasterInkSecondary,
    surfaceContainerLowest = AlabasterBackground,
    surfaceContainerLow = AlabasterSurfaceLow,
    surfaceContainer = AlabasterSurface,
    surfaceContainerHigh = AlabasterSurfaceHigh,
    surfaceContainerHighest = AlabasterSurfaceHighest,
    outlineVariant = AlabasterSurfaceHighest,
    error = LightErrorMutedCoral,
    onError = AlabasterBackground,
)

@Immutable
data class OpticalSpectrum(
    val focus: Color,
    val ready: Color,
    val thermal: Color,
    val error: Color,
    val readyContainer: Color,
    val onReadyContainer: Color,
    val thermalContainer: Color,
    val onThermalContainer: Color,
    val errorContainer: Color,
    val onErrorContainer: Color,
    val hairline: Color,
)

val LocalOpticalSpectrum = staticCompositionLocalOf<OpticalSpectrum> {
    error("LocalOpticalSpectrum must be provided inside TactilePrecisionTheme")
}

object InstrumentTypography {
    val section = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.sp,
        fontFeatureSettings = "tnum",
    )
    val chip = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Normal,
        fontSize = 12.5.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.sp,
        fontFeatureSettings = "tnum",
    )
    val meta = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Normal,
        fontSize = 11.sp,
        lineHeight = 15.sp,
        letterSpacing = 0.sp,
        fontFeatureSettings = "tnum",
    )
    val value = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 18.sp,
        letterSpacing = 0.sp,
        fontFeatureSettings = "tnum",
    )
    val hero = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 18.sp,
        lineHeight = 22.sp,
        letterSpacing = 0.sp,
        fontFeatureSettings = "tnum",
    )
    val button = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.Medium,
        fontSize = 14.sp,
        lineHeight = 18.sp,
        letterSpacing = 0.sp,
    )
}

private val TactileTypography = Typography(
    headlineSmall = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        lineHeight = 27.sp,
        letterSpacing = (-0.2).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = 0.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 22.sp,
        letterSpacing = 0.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.sp,
    ),
    labelMedium = InstrumentTypography.section,
    labelSmall = InstrumentTypography.meta,
)

@Composable
fun TactilePrecisionTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    dynamicColor: Boolean = false,
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val scheme: ColorScheme = when {
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            if (darkTheme) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        }
        darkTheme -> ObsidianColorScheme
        else -> AlabasterColorScheme
    }

    val baseFocus = if (darkTheme) DarkFocusSlateCobalt else LightFocusSlateCobalt
    val baseReady = if (darkTheme) DarkReadySageEmerald else LightReadySageEmerald
    val baseThermal = if (darkTheme) DarkThermalWarmQuartz else LightThermalWarmQuartz
    val baseError = if (darkTheme) DarkErrorMutedCoral else LightErrorMutedCoral

    val ready = harmoniseHue(baseReady, scheme.primary)
    val thermal = harmoniseHue(baseThermal, scheme.primary)
    val error = harmoniseHue(baseError, scheme.primary)

    val spectrum = OpticalSpectrum(
        focus = if (dynamicColor) scheme.primary else baseFocus,
        ready = ready,
        thermal = thermal,
        error = error,
        readyContainer = deriveContainer(ready, darkTheme),
        onReadyContainer = deriveOnContainer(ready, darkTheme),
        thermalContainer = deriveContainer(thermal, darkTheme),
        onThermalContainer = deriveOnContainer(thermal, darkTheme),
        errorContainer = deriveContainer(error, darkTheme),
        onErrorContainer = deriveOnContainer(error, darkTheme),
        hairline = if (darkTheme) ObsidianSurfaceHighest else AlabasterSurfaceHighest,
    )

    CompositionLocalProvider(LocalOpticalSpectrum provides spectrum) {
        MaterialTheme(
            colorScheme = scheme,
            typography = TactileTypography,
            content = content,
        )
    }
}

private data class Lch(val l: Double, val c: Double, val h: Double)

private fun srgbToLinear(c: Float): Double {
    val d = c.toDouble()
    return if (d <= 0.04045) d / 12.92 else ((d + 0.055) / 1.055).pow(2.4)
}

private fun linearToSrgb(c: Double): Float {
    val clamped = c.coerceIn(0.0, 1.0)
    val v = if (clamped <= 0.0031308) 12.92 * clamped else 1.055 * clamped.pow(1.0 / 2.4) - 0.055
    return v.coerceIn(0.0, 1.0).toFloat()
}

private fun colorToLch(color: Color): Lch {
    val r = srgbToLinear(color.red)
    val g = srgbToLinear(color.green)
    val b = srgbToLinear(color.blue)
    val x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    val y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    val z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    fun f(t: Double): Double = if (t > 0.008856) cbrt(t) else 7.787 * t + 16.0 / 116.0
    val fx = f(x)
    val fy = f(y)
    val fz = f(z)
    val l = 116.0 * fy - 16.0
    val a = 500.0 * (fx - fy)
    val bLab = 200.0 * (fy - fz)
    val c = hypot(a, bLab)
    var h = atan2(bLab, a) * 180.0 / PI
    if (h < 0.0) h += 360.0
    return Lch(l, c, h)
}

private fun lchToColor(lch: Lch): Color {
    val rad = lch.h * PI / 180.0
    val a = lch.c * cos(rad)
    val bLab = lch.c * sin(rad)
    val fy = (lch.l + 16.0) / 116.0
    val fx = fy + a / 500.0
    val fz = fy - bLab / 200.0
    fun finv(t: Double): Double = if (t * t * t > 0.008856) t * t * t else (t - 16.0 / 116.0) / 7.787
    val x = finv(fx) * 0.95047
    val y = finv(fy) * 1.00000
    val z = finv(fz) * 1.08883
    val r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    val g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    val b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return Color(linearToSrgb(r), linearToSrgb(g), linearToSrgb(b), 1f)
}

private fun harmoniseHue(accent: Color, primary: Color): Color {
    val p = colorToLch(primary)
    if (p.c < 5.0) return accent
    val a = colorToLch(accent)
    var delta = (p.h - a.h + 540.0) % 360.0 - 180.0
    val shift = (delta * 0.35).coerceIn(-15.0, 15.0)
    val nh = (a.h + shift + 360.0) % 360.0
    return lchToColor(Lch(a.l, a.c, nh))
}

private fun deriveContainer(accent: Color, darkTheme: Boolean): Color {
    val a = colorToLch(accent)
    return if (darkTheme) lchToColor(Lch(30.0, 30.0, a.h)) else lchToColor(Lch(92.0, 24.0, a.h))
}

private fun deriveOnContainer(accent: Color, darkTheme: Boolean): Color {
    val a = colorToLch(accent)
    return if (darkTheme) lchToColor(Lch(90.0, 20.0, a.h)) else lchToColor(Lch(30.0, 45.0, a.h))
}
