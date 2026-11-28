package com.example.service

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.media.ExifInterface
import android.net.Uri
import com.example.domain.model.QuadPoints
import com.example.domain.model.ScanFilter
import com.example.domain.model.ScanMode
import com.example.service.scanner.DocumentDetectorService
import com.example.service.scanner.QuadGeometry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class ImageProcessingService(
    private val context: Context,
    private val documentDetectorService: DocumentDetectorService = DocumentDetectorService()
) {

    suspend fun copyUriToFile(uri: Uri, targetFile: File): File = withContext(Dispatchers.IO) {
        val bitmap = decodeUriOriented(uri, maxDimension = 2200)
            ?: error("Could not decode selected image")
        FileOutputStream(targetFile).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
        }
        bitmap.recycle()
        targetFile
    }

    suspend fun decodeFileScaled(path: String, maxDimension: Int = 2000): Bitmap? =
        withContext(Dispatchers.IO) {
            val file = File(path)
            if (!file.exists()) return@withContext null
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(path, bounds)
            val sample = calculateInSampleSize(bounds.outWidth, bounds.outHeight, maxDimension)
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            val decoded = BitmapFactory.decodeFile(path, opts) ?: return@withContext null
            applyExifOrientation(decoded, runCatching { ExifInterface(path) }.getOrNull())
        }

    suspend fun decodeUriOriented(uri: Uri, maxDimension: Int = 2200): Bitmap? =
        withContext(Dispatchers.IO) {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return@withContext null
            val sample = calculateInSampleSize(bounds.outWidth, bounds.outHeight, maxDimension)
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            val decoded = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, opts)
            } ?: return@withContext null

            val exif = context.contentResolver.openInputStream(uri)?.use { stream ->
                runCatching { ExifInterface(stream) }.getOrNull()
            }
            applyExifOrientation(decoded, exif)
        }

    /**
     * Detects document corners using OpenCV multi-pass Canny/CLAHE/HSV contour pipeline.
     * Returns null when no reliable paper boundary is found.
     */
    suspend fun detectDocumentCorners(
        bitmap: Bitmap,
        scanMode: ScanMode = ScanMode.DOCUMENT
    ): QuadPoints? = withContext(Dispatchers.Default) {
        documentDetectorService.detectCornersInBitmap(bitmap, scanMode)
    }

    suspend fun renderEditedBitmap(
        rawPath: String,
        corners: QuadPoints,
        rotationDegrees: Int,
        filter: ScanFilter,
        brightness: Float,
        contrast: Float,
        maxDimension: Int = 1800
    ): Bitmap? = withContext(Dispatchers.Default) {
        val source = decodeFileScaled(rawPath, maxDimension) ?: return@withContext null
        try {
            renderEditedFromBitmap(source, corners, rotationDegrees, filter, brightness, contrast)
        } finally {
            if (!source.isRecycled) source.recycle()
        }
    }

    suspend fun renderEditedFromBitmap(
        source: Bitmap,
        corners: QuadPoints,
        rotationDegrees: Int,
        filter: ScanFilter,
        brightness: Float,
        contrast: Float
    ): Bitmap = withContext(Dispatchers.Default) {
        val warped = warpPerspective(source, corners)

        val rotated = if (rotationDegrees % 360 != 0) {
            val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            Bitmap.createBitmap(warped, 0, 0, warped.width, warped.height, matrix, true).also {
                if (it !== warped && warped !== source) warped.recycle()
            }
        } else {
            warped
        }

        val enhanced = applyEnhancements(rotated, filter, brightness, contrast)
        if (enhanced !== rotated && rotated !== source) rotated.recycle()
        enhanced
    }

    fun warpPerspective(source: Bitmap, corners: QuadPoints): Bitmap {
        documentDetectorService.warpPerspectiveOpenCv(source, corners)?.let { return it }

        val ordered = QuadGeometry.orderCorners(
            listOf(corners.topLeft, corners.topRight, corners.bottomRight, corners.bottomLeft)
        ) ?: corners

        val w = source.width.toFloat()
        val h = source.height.toFloat()

        val tlX = ordered.topLeft.x.coerceIn(0f, 1f) * w
        val tlY = ordered.topLeft.y.coerceIn(0f, 1f) * h
        val trX = ordered.topRight.x.coerceIn(0f, 1f) * w
        val trY = ordered.topRight.y.coerceIn(0f, 1f) * h
        val brX = ordered.bottomRight.x.coerceIn(0f, 1f) * w
        val brY = ordered.bottomRight.y.coerceIn(0f, 1f) * h
        val blX = ordered.bottomLeft.x.coerceIn(0f, 1f) * w
        val blY = ordered.bottomLeft.y.coerceIn(0f, 1f) * h

        val widthTop = hypot(trX - tlX, trY - tlY)
        val widthBottom = hypot(brX - blX, brY - blY)
        val outWidth = max(widthTop, widthBottom).roundToInt().coerceIn(64, source.width * 2)

        val heightLeft = hypot(blX - tlX, blY - tlY)
        val heightRight = hypot(brX - trX, brY - trY)
        val outHeight = max(heightLeft, heightRight).roundToInt().coerceIn(64, source.height * 2)

        val srcPoly = floatArrayOf(tlX, tlY, trX, trY, brX, brY, blX, blY)
        val dstPoly = floatArrayOf(
            0f, 0f,
            outWidth.toFloat(), 0f,
            outWidth.toFloat(), outHeight.toFloat(),
            0f, outHeight.toFloat()
        )

        val matrix = Matrix()
        val ok = matrix.setPolyToPoly(srcPoly, 0, dstPoly, 0, 4)
        if (!ok) return source

        val output = Bitmap.createBitmap(outWidth, outHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(source, matrix, paint)
        return output
    }

    fun applyEnhancements(
        source: Bitmap,
        filter: ScanFilter,
        brightness: Float,
        contrast: Float
    ): Bitmap {
        return when (filter) {
            ScanFilter.ORIGINAL -> applyColorMatrix(source, brightness, contrast, saturation = 1f)
            ScanFilter.AUTO_ENHANCE -> applyAutoEnhance(source, brightness, contrast)
            ScanFilter.GRAYSCALE -> applyColorMatrix(source, brightness, contrast * 1.15f, saturation = 0f)
            ScanFilter.MAGIC_COLOR -> applyMagicColor(source, brightness, contrast)
            ScanFilter.BLACK_AND_WHITE -> applyDocumentBinarization(source, brightness, contrast)
        }
    }

    private fun applyAutoEnhance(source: Bitmap, brightness: Float, contrast: Float): Bitmap {
        val claheApplied = documentDetectorService.applyAutoEnhanceOpenCv(source)
        if (claheApplied != null) {
            if (brightness == 0f && contrast == 1.0f) return claheApplied
            return applyColorMatrix(claheApplied, brightness, contrast, saturation = 1.06f).also {
                if (it !== claheApplied) claheApplied.recycle()
            }
        }
        return applyMagicColor(source, brightness + 0.04f, contrast * 1.08f)
    }

    private fun applyColorMatrix(
        source: Bitmap,
        brightness: Float,
        contrast: Float,
        saturation: Float
    ): Bitmap {
        val output = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        val satMatrix = ColorMatrix().apply { setSaturation(saturation) }
        val translate = (1f - contrast) * 128f + (brightness * 120f)
        val bcMatrix = ColorMatrix(
            floatArrayOf(
                contrast, 0f, 0f, 0f, translate,
                0f, contrast, 0f, 0f, translate,
                0f, 0f, contrast, 0f, translate,
                0f, 0f, 0f, 1f, 0f
            )
        )
        satMatrix.postConcat(bcMatrix)
        paint.colorFilter = ColorMatrixColorFilter(satMatrix)
        canvas.drawBitmap(source, 0f, 0f, paint)
        return output
    }

    private fun applyMagicColor(source: Bitmap, brightness: Float, contrast: Float): Bitmap {
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        val effectiveContrast = (contrast * 1.24f).coerceIn(0.6f, 2.2f)
        val bias = brightness * 90f + 16f

        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF

            val lum = (0.299f * r + 0.587f * g + 0.114f * b)
            // Lift bright paper backgrounds smoothly toward crisp white while preserving ink
            val lift = if (lum > 165f) (lum - 165f) * 0.45f else 0f

            val nr = (((r - 128f) * effectiveContrast + 128f) + bias + lift).roundToInt().coerceIn(0, 255)
            val ng = (((g - 128f) * effectiveContrast + 128f) + bias + lift).roundToInt().coerceIn(0, 255)
            val nb = (((b - 128f) * effectiveContrast + 128f) + bias + lift).roundToInt().coerceIn(0, 255)
            pixels[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
        }

        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(pixels, 0, w, 0, 0, w, h)
        }
    }

    private fun applyDocumentBinarization(source: Bitmap, brightness: Float, contrast: Float): Bitmap {
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        val gray = IntArray(w * h)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            gray[i] = (0.299f * r + 0.587f * g + 0.114f * b).roundToInt()
        }

        // Integral image for fast local adaptive threshold (Sauvola/Bradley-style)
        val integral = LongArray((w + 1) * (h + 1))
        for (y in 1..h) {
            var rowSum = 0L
            for (x in 1..w) {
                rowSum += gray[(y - 1) * w + (x - 1)]
                integral[y * (w + 1) + x] = integral[(y - 1) * (w + 1) + x] + rowSum
            }
        }

        val radius = max(8, min(w, h) / 28)
        val sensitivity = (0.86f - brightness * 0.14f - (contrast - 1f) * 0.08f).coerceIn(0.65f, 0.96f)

        for (y in 0 until h) {
            val y1 = max(0, y - radius)
            val y2 = min(h - 1, y + radius)
            for (x in 0 until w) {
                val x1 = max(0, x - radius)
                val x2 = min(w - 1, x + radius)
                val count = (x2 - x1 + 1) * (y2 - y1 + 1)
                val sum = integral[(y2 + 1) * (w + 1) + (x2 + 1)] -
                    integral[y1 * (w + 1) + (x2 + 1)] -
                    integral[(y2 + 1) * (w + 1) + x1] +
                    integral[y1 * (w + 1) + x1]
                val localMean = sum.toFloat() / count
                val idx = y * w + x
                val isInk = gray[idx] < (localMean * sensitivity)
                pixels[idx] = if (isInk) 0xFF111815.toInt() else 0xFFFFFFFF.toInt()
            }
        }

        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(pixels, 0, w, 0, 0, w, h)
        }
    }

    private fun applyExifOrientation(bitmap: Bitmap, exif: ExifInterface?): Bitmap {
        val orientation = exif?.getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL
        ) ?: ExifInterface.ORIENTATION_NORMAL

        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> return bitmap
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true).also {
            if (it !== bitmap) bitmap.recycle()
        }
    }

    private fun calculateInSampleSize(width: Int, height: Int, maxDim: Int): Int {
        var inSampleSize = 1
        while (width / inSampleSize > maxDim || height / inSampleSize > maxDim) {
            inSampleSize *= 2
        }
        return inSampleSize
    }
}
