package com.example.service.scanner

import android.graphics.Bitmap
import android.util.Log
import androidx.camera.core.ImageProxy
import com.example.domain.model.NormalizedPoint
import com.example.domain.model.QuadPoints
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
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

class DocumentDetectorService {

    fun analyzeCameraFrame(
        imageProxy: ImageProxy,
        isFrontCamera: Boolean,
        previewWidth: Int,
        previewHeight: Int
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
            rowStride = yPlane.rowStride
        )

        var rotatedMat: Mat? = null
        var flippedMat: Mat? = null
        try {
            rotatedMat = rotateGrayMat(rawMat, imageProxy.imageInfo.rotationDegrees)
            val orientedMat = if (isFrontCamera) {
                flippedMat = Mat()
                Core.flip(rotatedMat, flippedMat, 1)
                flippedMat
            } else {
                rotatedMat
            }

            val brightness = Core.mean(orientedMat).`val`[0]
            val sharpness = computeLaplacianVariance(orientedMat)
            val imageQuad = detectQuadFromGrayMat(orientedMat)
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
            rawMat.release()
            if (rotatedMat !== rawMat) rotatedMat?.release()
            flippedMat?.release()
        }
    }

    fun detectCornersInBitmap(bitmap: Bitmap): QuadPoints? {
        if (!OpenCvInitializer.ensureInitialized()) return null
        val rgba = Mat()
        val gray = Mat()
        try {
            Utils.bitmapToMat(bitmap, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
            return detectQuadFromGrayMat(gray)
        } finally {
            rgba.release()
            gray.release()
        }
    }

    fun warpPerspectiveOpenCv(source: Bitmap, corners: QuadPoints): Bitmap? {
        if (!OpenCvInitializer.ensureInitialized()) return null

        val srcMat = Mat()
        val srcPoints = MatOfPoint2f()
        val dstPoints = MatOfPoint2f()
        val transform = Mat()
        val dstMat = Mat()

        try {
            Utils.bitmapToMat(source, srcMat)
            val w = source.width.toDouble()
            val h = source.height.toDouble()

            val tl = Point(corners.topLeft.x * w, corners.topLeft.y * h)
            val tr = Point(corners.topRight.x * w, corners.topRight.y * h)
            val br = Point(corners.bottomRight.x * w, corners.bottomRight.y * h)
            val bl = Point(corners.bottomLeft.x * w, corners.bottomLeft.y * h)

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

    private fun detectQuadFromGrayMat(gray: Mat): QuadPoints? {
        val maxDim = 480.0
        val scale = min(maxDim / max(gray.cols(), gray.rows()), 1.0)
        val resized = Mat()
        val blurred = Mat()
        val morphed = Mat()
        val otsuBin = Mat()
        val edges = Mat()
        val adaptive = Mat()
        val closeKernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 7.0))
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

            // 1. Gaussian noise reduction + morphological closing to suppress inner text
            Imgproc.GaussianBlur(resized, blurred, Size(5.0, 5.0), 0.0)
            Imgproc.morphologyEx(blurred, morphed, Imgproc.MORPH_CLOSE, closeKernel)

            // 2. Dynamic Otsu-guided Canny edge detection
            val otsuThreshold = Imgproc.threshold(
                morphed,
                otsuBin,
                0.0,
                255.0,
                Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU
            )
            val lowCanny = max(20.0, otsuThreshold * 0.45)
            val highCanny = min(220.0, max(lowCanny + 30.0, otsuThreshold * 1.15))
            Imgproc.Canny(morphed, edges, lowCanny, highCanny)
            Imgproc.dilate(edges, edges, dilateKernel)

            // 3. Extract and validate 4-corner quadrilateral from Canny edges
            findBestQuadInBinary(edges, resized.cols(), resized.rows())?.let { return it }

            // 4. Fallback pass using Adaptive Threshold for low-contrast / uneven lighting
            Imgproc.adaptiveThreshold(
                morphed,
                adaptive,
                255.0,
                Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY,
                15,
                4.0
            )
            Imgproc.Canny(adaptive, edges, 40.0, 120.0)
            Imgproc.dilate(edges, edges, dilateKernel)
            return findBestQuadInBinary(edges, resized.cols(), resized.rows())
        } finally {
            resized.release()
            blurred.release()
            morphed.release()
            otsuBin.release()
            edges.release()
            adaptive.release()
            closeKernel.release()
            dilateKernel.release()
        }
    }

    private fun findBestQuadInBinary(binary: Mat, width: Int, height: Int): QuadPoints? {
        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        val frameArea = width.toDouble() * height.toDouble()
        try {
            Imgproc.findContours(
                binary,
                contours,
                hierarchy,
                Imgproc.RETR_EXTERNAL,
                Imgproc.CHAIN_APPROX_SIMPLE
            )
            val sorted = contours
                .sortedByDescending { Imgproc.contourArea(it) }
                .take(12)

            for (contour in sorted) {
                val area = Imgproc.contourArea(contour)
                if (area < frameArea * 0.08 || area > frameArea * 0.96) continue

                val contour2f = MatOfPoint2f(*contour.toArray())
                val approx2f = MatOfPoint2f()
                try {
                    val peri = Imgproc.arcLength(contour2f, true)
                    for (epsFactor in listOf(0.02, 0.035, 0.05)) {
                        Imgproc.approxPolyDP(contour2f, approx2f, epsFactor * peri, true)
                        if (approx2f.rows() == 4) {
                            val approxInt = MatOfPoint(*approx2f.toArray())
                            val convex = Imgproc.isContourConvex(approxInt)
                            approxInt.release()
                            if (convex) {
                                val normalized = approx2f.toArray().map { p ->
                                    NormalizedPoint(
                                        x = (p.x / width.toDouble()).toFloat(),
                                        y = (p.y / height.toDouble()).toFloat()
                                    )
                                }
                                val ordered = QuadGeometry.orderCorners(normalized)
                                if (ordered != null && QuadGeometry.validateDocumentQuad(ordered)) {
                                    return ordered
                                }
                            }
                        }
                    }
                } finally {
                    contour2f.release()
                    approx2f.release()
                }
            }
            return null
        } finally {
            hierarchy.release()
            contours.forEach { it.release() }
        }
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
        rowStride: Int
    ): Mat {
        buffer.rewind()
        val data = ByteArray(width * height)
        if (rowStride == width && buffer.remaining() >= data.size) {
            buffer.get(data)
        } else {
            val rowBuf = ByteArray(rowStride)
            for (y in 0 until height) {
                val toRead = min(rowStride, buffer.remaining())
                if (toRead <= 0) break
                buffer.get(rowBuf, 0, toRead)
                val copyLen = min(width, toRead)
                System.arraycopy(rowBuf, 0, data, y * width, copyLen)
            }
        }
        return Mat(height, width, CvType.CV_8UC1).apply {
            put(0, 0, data)
        }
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
