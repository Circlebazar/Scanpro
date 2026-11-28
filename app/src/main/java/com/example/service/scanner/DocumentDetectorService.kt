package com.example.service.scanner

import android.graphics.Bitmap
import android.graphics.Rect as AndroidRect
import android.util.Log
import androidx.camera.core.ImageProxy
import com.example.domain.model.NormalizedPoint
import com.example.domain.model.QuadPoints
import com.example.domain.model.ScanMode
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object OpenCvInitializer {
    private const val TAG = "OpenCvInitializer"

    @Volatile
    var isInitialized: Boolean = false
        private set

    fun ensureInitialized(): Boolean {
        if (isInitialized) return true
        return synchronized(this) {
            if (isInitialized) return true
            val ok = runCatching { OpenCVLoader.initLocal() }.getOrElse { err ->
                Log.e(TAG, "Failed to initialize OpenCV", err)
                false
            }
            isInitialized = ok
            if (ok) {
                Log.i(TAG, "OpenCV initialized via initLocal()")
            } else {
                Log.w(TAG, "OpenCV initLocal() returned false")
            }
            ok
        }
    }
}

data class FrameDetectionResult(
    val previewQuad: QuadPoints?,
    val imageQuad: QuadPoints?,
    val brightness: Double,
    val sharpnessVariance: Double
)

private data class ScoredQuad(
    val quad: QuadPoints,
    val score: Double
)

class DocumentDetectorService {

    fun analyzeCameraFrame(
        imageProxy: ImageProxy,
        isFrontCamera: Boolean,
        previewWidth: Int,
        previewHeight: Int,
        scanMode: ScanMode = ScanMode.DOCUMENT
    ): FrameDetectionResult {
        if (!OpenCvInitializer.ensureInitialized()) {
            return FrameDetectionResult(null, null, 128.0, 100.0)
        }

        val yPlane = imageProxy.planes.firstOrNull()
            ?: return FrameDetectionResult(null, null, 128.0, 100.0)

        val rawMat = extractYPlaneMat(
            buffer = yPlane.buffer,
            width = imageProxy.width,
            height = imageProxy.height,
            rowStride = yPlane.rowStride,
            pixelStride = yPlane.pixelStride
        )

        var croppedMat: Mat? = null
        var rotatedMat: Mat? = null
        var flippedMat: Mat? = null
        try {
            croppedMat = cropToValidRect(rawMat, imageProxy.cropRect)
            rotatedMat = rotateGrayMat(croppedMat, imageProxy.imageInfo.rotationDegrees)
            val orientedMat = if (isFrontCamera) {
                flippedMat = Mat()
                Core.flip(rotatedMat, flippedMat, 1)
                flippedMat
            } else {
                rotatedMat
            }

            val brightness = Core.mean(orientedMat).`val`[0]
            val sharpness = computeLaplacianVariance(orientedMat)
            val imageQuad = detectQuadFromGrayMat(orientedMat, scanMode = scanMode)
            val previewQuad = imageQuad?.let { quad ->
                QuadGeometry.mapImageQuadToPreviewFillCenter(
                    quad = quad,
                    imageWidth = orientedMat.cols(),
                    imageHeight = orientedMat.rows(),
                    previewWidth = previewWidth,
                    previewHeight = previewHeight
                )
            }

            return FrameDetectionResult(
                previewQuad = previewQuad,
                imageQuad = imageQuad,
                brightness = brightness,
                sharpnessVariance = sharpness
            )
        } finally {
            if (flippedMat != null) flippedMat.release()
            if (rotatedMat != null && rotatedMat !== croppedMat) rotatedMat.release()
            if (croppedMat != null && croppedMat !== rawMat) croppedMat.release()
            rawMat.release()
        }
    }

    fun detectCornersInBitmap(bitmap: Bitmap, scanMode: ScanMode = ScanMode.DOCUMENT): QuadPoints? {
        if (!OpenCvInitializer.ensureInitialized()) return null
        val rgba = Mat()
        val bgr = Mat()
        val gray = Mat()
        val hsv = Mat()
        val saturation = Mat()
        try {
            Utils.bitmapToMat(bitmap, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)

            // Primary luminance + CLAHE + adaptive detection
            val grayBest = detectBestScoredQuadFromGrayMat(gray, scanMode)

            // Color-saturation channel detects white/neutral paper on colorful/wooden desks
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
            Imgproc.cvtColor(bgr, hsv, Imgproc.COLOR_BGR2HSV)
            Core.extractChannel(hsv, saturation, 1)
            val satBest = detectBestScoredQuadFromGrayMat(saturation, scanMode)

            return when {
                grayBest != null && satBest != null ->
                    if (grayBest.score >= satBest.score) grayBest.quad else satBest.quad
                grayBest != null -> grayBest.quad
                satBest != null -> satBest.quad
                else -> null
            }
        } finally {
            rgba.release()
            bgr.release()
            gray.release()
            hsv.release()
            saturation.release()
        }
    }

    fun warpPerspectiveOpenCv(source: Bitmap, corners: QuadPoints): Bitmap? {
        if (!OpenCvInitializer.ensureInitialized()) return null

        val ordered = QuadGeometry.orderCorners(
            listOf(corners.topLeft, corners.topRight, corners.bottomRight, corners.bottomLeft)
        ) ?: corners

        val srcMat = Mat()
        val srcPoints = MatOfPoint2f()
        val dstPoints = MatOfPoint2f()
        val transform = Mat()
        val dstMat = Mat()

        try {
            Utils.bitmapToMat(source, srcMat)
            val w = source.width.toDouble()
            val h = source.height.toDouble()

            val tl = Point(ordered.topLeft.x * w, ordered.topLeft.y * h)
            val tr = Point(ordered.topRight.x * w, ordered.topRight.y * h)
            val br = Point(ordered.bottomRight.x * w, ordered.bottomRight.y * h)
            val bl = Point(ordered.bottomLeft.x * w, ordered.bottomLeft.y * h)

            val widthTop = hypot(tr.x - tl.x, tr.y - tl.y)
            val widthBottom = hypot(br.x - bl.x, br.y - bl.y)
            val outWidth = max(widthTop, widthBottom).roundToInt().coerceIn(64, source.width * 2)

            val heightLeft = hypot(bl.x - tl.x, bl.y - tl.y)
            val heightRight = hypot(br.x - tr.x, br.y - tr.y)
            val outHeight = max(heightLeft, heightRight).roundToInt().coerceIn(64, source.height * 2)

            srcPoints.fromArray(tl, tr, br, bl)
            dstPoints.fromArray(
                Point(0.0, 0.0),
                Point(outWidth.toDouble(), 0.0),
                Point(outWidth.toDouble(), outHeight.toDouble()),
                Point(0.0, outHeight.toDouble())
            )

            val matrix = Imgproc.getPerspectiveTransform(srcPoints, dstPoints)
            matrix.copyTo(transform)
            matrix.release()

            Imgproc.warpPerspective(
                srcMat,
                dstMat,
                transform,
                Size(outWidth.toDouble(), outHeight.toDouble()),
                Imgproc.INTER_CUBIC
            )

            val outBitmap = Bitmap.createBitmap(outWidth, outHeight, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(dstMat, outBitmap)
            return outBitmap
        } finally {
            srcMat.release()
            srcPoints.release()
            dstPoints.release()
            transform.release()
            dstMat.release()
        }
    }

    /**
     * Auto Enhance using OpenCV Lab L-channel CLAHE + illumination lift so shadowed documents become crisp.
     */
    fun applyAutoEnhanceOpenCv(source: Bitmap): Bitmap? {
        if (!OpenCvInitializer.ensureInitialized()) return null

        val rgba = Mat()
        val rgb = Mat()
        val lab = Mat()
        val lChannel = Mat()
        val enhancedL = Mat()
        val mergedLab = Mat()
        val outRgb = Mat()
        val outRgba = Mat()
        val channels = ArrayList<Mat>(3)

        try {
            Utils.bitmapToMat(source, rgba)
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
            Imgproc.cvtColor(rgb, lab, Imgproc.COLOR_RGB2Lab)
            Core.split(lab, channels)
            if (channels.size != 3) return null

            channels[0].copyTo(lChannel)
            val clahe = Imgproc.createCLAHE(2.2, Size(8.0, 8.0))
            clahe.apply(lChannel, enhancedL)

            // Slight brightness lift + white point stretch on L channel
            Core.normalize(enhancedL, enhancedL, 0.0, 255.0, Core.NORM_MINMAX)
            enhancedL.copyTo(channels[0])
            Core.merge(channels, mergedLab)
            Imgproc.cvtColor(mergedLab, outRgb, Imgproc.COLOR_Lab2RGB)
            Imgproc.cvtColor(outRgb, outRgba, Imgproc.COLOR_RGB2RGBA)

            val outBitmap = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(outRgba, outBitmap)
            return outBitmap
        } finally {
            channels.forEach { it.release() }
            rgba.release()
            rgb.release()
            lab.release()
            lChannel.release()
            enhancedL.release()
            mergedLab.release()
            outRgb.release()
            outRgba.release()
        }
    }

    private fun detectQuadFromGrayMat(gray: Mat, scanMode: ScanMode): QuadPoints? {
        return detectBestScoredQuadFromGrayMat(gray, scanMode)?.quad
    }

    private fun detectBestScoredQuadFromGrayMat(gray: Mat, scanMode: ScanMode): ScoredQuad? {
        val maxDim = 640.0
        val scale = min(maxDim / max(gray.cols(), gray.rows()), 1.0)
        val resized = Mat()
        val blurred = Mat()
        val morphed = Mat()
        val claheMat = Mat()
        val claheBlur = Mat()
        val otsuBin = Mat()
        val edges = Mat()
        val adaptive = Mat()
        val gradX = Mat()
        val gradY = Mat()
        val gradMag = Mat()

        val closeKernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 7.0))
        val edgeBridgeKernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
        val openKernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
        val dilateKernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))

        try {
            if (scale < 1.0) {
                Imgproc.resize(
                    gray,
                    resized,
                    Size((gray.cols() * scale).coerceAtLeast(32.0), (gray.rows() * scale).coerceAtLeast(32.0)),
                    0.0,
                    0.0,
                    Imgproc.INTER_AREA
                )
            } else {
                gray.copyTo(resized)
            }

            val w = resized.cols()
            val h = resized.rows()

            // 1. Gaussian noise reduction + morphological closing to suppress inner text
            Imgproc.GaussianBlur(resized, blurred, Size(5.0, 5.0), 0.0)
            Imgproc.morphologyEx(blurred, morphed, Imgproc.MORPH_CLOSE, closeKernel)

            // Precompute normalized gradient magnitude for perimeter edge scoring
            Imgproc.Sobel(blurred, gradX, CvType.CV_32F, 1, 0, 3)
            Imgproc.Sobel(blurred, gradY, CvType.CV_32F, 0, 1, 3)
            Core.magnitude(gradX, gradY, gradMag)

            val candidates = mutableListOf<ScoredQuad>()
            val minAreaFrac = when (scanMode) {
                ScanMode.ID_CARD, ScanMode.PASSPORT -> 0.05f
                ScanMode.RECEIPT -> 0.05f
                ScanMode.DOCUMENT -> 0.07f
            }

            // Pass 1A: Dynamic Otsu-guided Canny (standard high-contrast edges)
            val otsuThreshold = Imgproc.threshold(
                morphed,
                otsuBin,
                0.0,
                255.0,
                Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU
            )
            val lowCanny = max(24.0, otsuThreshold * 0.42)
            val highCanny = min(220.0, max(lowCanny + 35.0, otsuThreshold * 1.12))
            Imgproc.Canny(morphed, edges, lowCanny, highCanny)
            Imgproc.dilate(edges, edges, dilateKernel)
            collectQuadsFromBinary(edges, w, h, gradMag, minAreaFrac, candidates)

            // Early return if we already found a rock-solid, strongly edge-supported document
            val topPass1 = candidates.maxByOrNull { it.score }
            if (topPass1 != null && topPass1.score >= 0.72) {
                return topPass1
            }

            // Pass 1B: Sensitive Canny with edge-bridging close (light paper on light/wood desk)
            Imgproc.Canny(morphed, edges, max(14.0, otsuThreshold * 0.22), max(48.0, otsuThreshold * 0.68))
            Imgproc.morphologyEx(edges, edges, Imgproc.MORPH_CLOSE, edgeBridgeKernel)
            collectQuadsFromBinary(edges, w, h, gradMag, minAreaFrac, candidates)

            // Pass 2: CLAHE shadow normalization + Canny (handles shadows & uneven lighting)
            val clahe = Imgproc.createCLAHE(2.4, Size(8.0, 8.0))
            clahe.apply(morphed, claheMat)
            Imgproc.GaussianBlur(claheMat, claheBlur, Size(5.0, 5.0), 0.0)
            Imgproc.Canny(claheBlur, edges, 34.0, 108.0)
            Imgproc.morphologyEx(edges, edges, Imgproc.MORPH_CLOSE, edgeBridgeKernel)
            collectQuadsFromBinary(edges, w, h, gradMag, minAreaFrac, candidates)

            // Pass 3: Solid Otsu paper region (helps on slightly soft/out-of-focus paper)
            Imgproc.morphologyEx(otsuBin, otsuBin, Imgproc.MORPH_OPEN, openKernel)
            Imgproc.morphologyEx(otsuBin, otsuBin, Imgproc.MORPH_CLOSE, closeKernel)
            collectQuadsFromBinary(otsuBin, w, h, gradMag, minAreaFrac, candidates)

            // Pass 4: Adaptive threshold fallback for textured desks & low contrast
            Imgproc.adaptiveThreshold(
                morphed,
                adaptive,
                255.0,
                Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY,
                21,
                5.0
            )
            Imgproc.morphologyEx(adaptive, adaptive, Imgproc.MORPH_OPEN, openKernel)
            Imgproc.Canny(adaptive, edges, 40.0, 120.0)
            Imgproc.dilate(edges, edges, dilateKernel)
            collectQuadsFromBinary(edges, w, h, gradMag, minAreaFrac, candidates)

            return candidates.maxByOrNull { it.score }?.takeIf { it.score >= 0.34 }
        } finally {
            resized.release()
            blurred.release()
            morphed.release()
            claheMat.release()
            claheBlur.release()
            otsuBin.release()
            edges.release()
            adaptive.release()
            gradX.release()
            gradY.release()
            gradMag.release()
            closeKernel.release()
            edgeBridgeKernel.release()
            openKernel.release()
            dilateKernel.release()
        }
    }

    private fun collectQuadsFromBinary(
        binary: Mat,
        width: Int,
        height: Int,
        gradMag: Mat,
        minAreaFraction: Float,
        outCandidates: MutableList<ScoredQuad>
    ) {
        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        val frameArea = width.toDouble() * height.toDouble()

        try {
            // RETR_LIST avoids missing the paper when an outer desk line or shadow border wraps it
            Imgproc.findContours(
                binary,
                contours,
                hierarchy,
                Imgproc.RETR_LIST,
                Imgproc.CHAIN_APPROX_SIMPLE
            )
            val sorted = contours
                .sortedByDescending { Imgproc.contourArea(it) }
                .take(18)

            for (contour in sorted) {
                val area = Imgproc.contourArea(contour)
                if (area < frameArea * minAreaFraction || area > frameArea * 0.94) continue

                val candidateQuad = approximateQuad(contour, width, height, minAreaFraction)
                    ?: approximateHullQuad(contour, width, height, minAreaFraction)
                    ?: continue

                val score = scoreQuadCandidate(candidateQuad, gradMag, width, height)
                if (score > 0.0) {
                    outCandidates += ScoredQuad(candidateQuad, score)
                }
            }
        } finally {
            hierarchy.release()
            contours.forEach { it.release() }
        }
    }

    private fun approximateQuad(
        contour: MatOfPoint,
        width: Int,
        height: Int,
        minAreaFraction: Float
    ): QuadPoints? {
        val contour2f = MatOfPoint2f(*contour.toArray())
        val approx2f = MatOfPoint2f()
        try {
            val peri = Imgproc.arcLength(contour2f, true)
            for (epsFactor in listOf(0.016, 0.025, 0.038, 0.052)) {
                Imgproc.approxPolyDP(contour2f, approx2f, epsFactor * peri, true)
                if (approx2f.rows() == 4) {
                    val approxInt = MatOfPoint(*approx2f.toArray())
                    val convex = Imgproc.isContourConvex(approxInt)
                    approxInt.release()
                    if (!convex) continue

                    val normalized = approx2f.toArray().map { p ->
                        NormalizedPoint(
                            x = (p.x / width.toDouble()).toFloat(),
                            y = (p.y / height.toDouble()).toFloat()
                        )
                    }
                    val ordered = QuadGeometry.orderCorners(normalized) ?: continue
                    if (QuadGeometry.validateDocumentQuad(ordered, minAreaFraction = minAreaFraction, maxAreaFraction = 0.94f)) {
                        return ordered
                    }
                }
            }
            return null
        } finally {
            contour2f.release()
            approx2f.release()
        }
    }

    private fun approximateHullQuad(
        contour: MatOfPoint,
        width: Int,
        height: Int,
        minAreaFraction: Float
    ): QuadPoints? {
        val hullIndices = MatOfInt()
        val hullPoints = MatOfPoint()
        return try {
            Imgproc.convexHull(contour, hullIndices)
            val pts = contour.toArray()
            val idxs = hullIndices.toArray()
            if (idxs.size < 4) return null
            val hullArr = Array(idxs.size) { i -> pts[idxs[i]] }
            hullPoints.fromArray(*hullArr)
            approximateQuad(hullPoints, width, height, minAreaFraction)
        } finally {
            hullIndices.release()
            hullPoints.release()
        }
    }

    private fun scoreQuadCandidate(
        quad: QuadPoints,
        gradMag: Mat,
        width: Int,
        height: Int
    ): Double {
        val area = QuadGeometry.polygonArea(
            listOf(quad.topLeft, quad.topRight, quad.bottomRight, quad.bottomLeft)
        ).toDouble()

        val borderCorners = QuadGeometry.countBorderHuggingCorners(quad, margin = 0.015f)
        // Reject full-frame sensor border false positives
        if (borderCorners >= 3 && area > 0.84) return -1.0

        val pts = listOf(quad.topLeft, quad.topRight, quad.bottomRight, quad.bottomLeft)
        var strongSides = 0
        var edgeStrengthSum = 0.0

        for (side in 0 until 4) {
            val a = pts[side]
            val b = pts[(side + 1) % 4]
            val sideStrength = sampleEdgeGradient(gradMag, width, height, a, b)
            edgeStrengthSum += sideStrength
            if (sideStrength >= 18.0) strongSides++
        }

        // Real paper boundaries must show gradient contrast along at least 2 sides
        if (strongSides < 2) return -1.0

        val avgEdgeNorm = (edgeStrengthSum / 4.0 / 90.0).coerceIn(0.0, 1.0)
        val sideCoverage = strongSides / 4.0
        val rectangularity = QuadGeometry.minAspectRectangularity(quad).toDouble()
        val areaScore = when {
            area in 0.16..0.82 -> 1.0
            area < 0.16 -> (area / 0.16).coerceIn(0.35, 1.0)
            else -> ((0.96 - area) / 0.14).coerceIn(0.3, 1.0)
        }
        val borderPenalty = borderCorners * 0.12

        return (0.42 * avgEdgeNorm + 0.24 * sideCoverage + 0.18 * areaScore + 0.16 * rectangularity - borderPenalty)
            .coerceAtLeast(0.0)
    }

    private fun sampleEdgeGradient(
        gradMag: Mat,
        width: Int,
        height: Int,
        a: NormalizedPoint,
        b: NormalizedPoint
    ): Double {
        val steps = 14
        var sum = 0.0
        var count = 0
        for (i in 1 until steps) {
            val t = i.toFloat() / steps.toFloat()
            val px = ((a.x + (b.x - a.x) * t) * (width - 1)).roundToInt().coerceIn(1, width - 2)
            val py = ((a.y + (b.y - a.y) * t) * (height - 1)).roundToInt().coerceIn(1, height - 2)

            // Take local 3x3 max gradient around sampled line point to allow slight approxPolyDP offset
            var localMax = 0.0
            for (dy in -1..1) {
                for (dx in -1..1) {
                    val v = gradMag.get(py + dy, px + dx)?.firstOrNull() ?: 0.0
                    if (v > localMax) localMax = v
                }
            }
            sum += localMax
            count++
        }
        return if (count > 0) sum / count else 0.0
    }

    private fun computeLaplacianVariance(gray: Mat): Double {
        val scaled = Mat()
        val lap = Mat()
        val mean = MatOfDouble()
        val stdDev = MatOfDouble()
        try {
            val scale = min(240.0 / max(gray.cols(), gray.rows()), 1.0)
            if (scale < 1.0) {
                Imgproc.resize(
                    gray,
                    scaled,
                    Size((gray.cols() * scale).coerceAtLeast(32.0), (gray.rows() * scale).coerceAtLeast(32.0))
                )
            } else {
                gray.copyTo(scaled)
            }
            Imgproc.Laplacian(scaled, lap, CvType.CV_64F)
            Core.meanStdDev(lap, mean, stdDev)
            val sigma = stdDev.toArray().firstOrNull() ?: 0.0
            return sigma * sigma
        } finally {
            scaled.release()
            lap.release()
            mean.release()
            stdDev.release()
        }
    }

    private fun extractYPlaneMat(
        buffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int
    ): Mat {
        val dup = buffer.duplicate()
        dup.rewind()
        val data = ByteArray(width * height)
        val capacity = dup.limit()

        if (pixelStride == 1 && rowStride == width && capacity >= data.size) {
            dup.get(data)
        } else if (pixelStride == 1) {
            val rowBuf = ByteArray(rowStride)
            for (y in 0 until height) {
                val rowStart = y * rowStride
                if (rowStart >= capacity) break
                dup.position(rowStart)
                val toRead = min(width, capacity - rowStart)
                dup.get(rowBuf, 0, toRead)
                System.arraycopy(rowBuf, 0, data, y * width, toRead)
            }
        } else {
            for (y in 0 until height) {
                val rowStart = y * rowStride
                for (x in 0 until width) {
                    val idx = rowStart + x * pixelStride
                    if (idx >= capacity) break
                    data[y * width + x] = dup.get(idx)
                }
            }
        }

        return Mat(height, width, CvType.CV_8UC1).apply {
            put(0, 0, data)
        }
    }

    private fun cropToValidRect(src: Mat, cropRect: AndroidRect): Mat {
        val left = cropRect.left.coerceIn(0, src.cols() - 1)
        val top = cropRect.top.coerceIn(0, src.rows() - 1)
        val right = cropRect.right.coerceIn(left + 1, src.cols())
        val bottom = cropRect.bottom.coerceIn(top + 1, src.rows())
        val cw = right - left
        val ch = bottom - top
        if (left == 0 && top == 0 && cw == src.cols() && ch == src.rows()) {
            return src
        }
        val sub = Mat(src, Rect(left, top, cw, ch))
        return sub.clone().also { sub.release() }
    }

    private fun rotateGrayMat(src: Mat, rotationDegrees: Int): Mat {
        val code = when (((rotationDegrees % 360) + 360) % 360) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> return src
        }
        val dst = Mat()
        Core.rotate(src, dst, code)
        return dst
    }
}
