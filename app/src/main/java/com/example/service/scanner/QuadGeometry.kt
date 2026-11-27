package com.example.service.scanner

import com.example.domain.model.NormalizedPoint
import com.example.domain.model.QuadPoints
import kotlin.math.acos
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

object QuadGeometry {

    fun orderCorners(points: List<NormalizedPoint>): QuadPoints? {
        if (points.size != 4) return null
        val clamped = points.map {
            NormalizedPoint(it.x.coerceIn(0f, 1f), it.y.coerceIn(0f, 1f))
        }

        val tl = clamped.minByOrNull { it.x + it.y } ?: return null
        val br = clamped.maxByOrNull { it.x + it.y } ?: return null
        val remaining = clamped.filter { it !== tl && it !== br }
        if (remaining.size != 2) return null

        val tr = remaining.maxByOrNull { it.x - it.y } ?: return null
        val bl = remaining.minByOrNull { it.x - it.y } ?: return null

        val distinctCount = setOf(tl, tr, br, bl).size
        if (distinctCount < 4) return null

        return QuadPoints(topLeft = tl, topRight = tr, bottomRight = br, bottomLeft = bl)
    }

    fun validateDocumentQuad(
        quad: QuadPoints,
        minAreaFraction: Float = 0.08f,
        maxAreaFraction: Float = 0.96f
    ): Boolean {
        val pts = listOf(quad.topLeft, quad.topRight, quad.bottomRight, quad.bottomLeft)
        val area = polygonArea(pts)
        if (area < minAreaFraction || area > maxAreaFraction) return false

        // Ensure clockwise / consistent winding and no self-intersection via positive cross products
        val crossSigns = (0 until 4).map { i ->
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            val c = pts[(i + 2) % 4]
            val abx = b.x - a.x
            val aby = b.y - a.y
            val bcx = c.x - b.x
            val bcy = c.y - b.y
            abx * bcy - aby * bcx
        }
        val allPos = crossSigns.all { it > 0.0005f }
        val allNeg = crossSigns.all { it < -0.0005f }
        if (!allPos && !allNeg) return false

        // Validate interior angles roughly within [38°, 142°]
        for (i in 0 until 4) {
            val prev = pts[(i + 3) % 4]
            val curr = pts[i]
            val next = pts[(i + 1) % 4]
            val angleDeg = interiorAngleDegrees(prev, curr, next)
            if (angleDeg < 38.0 || angleDeg > 142.0) return false
        }

        val topW = distance(quad.topLeft, quad.topRight)
        val bottomW = distance(quad.bottomLeft, quad.bottomRight)
        val leftH = distance(quad.topLeft, quad.bottomLeft)
        val rightH = distance(quad.topRight, quad.bottomRight)

        if (minOf(topW, bottomW, leftH, rightH) < 0.14f) return false

        val widthRatio = min(topW, bottomW) / max(topW, bottomW)
        val heightRatio = min(leftH, rightH) / max(leftH, rightH)
        if (widthRatio < 0.35f || heightRatio < 0.35f) return false

        val avgW = (topW + bottomW) * 0.5f
        val avgH = (leftH + rightH) * 0.5f
        val aspect = avgW / avgH.coerceAtLeast(0.01f)
        if (aspect < 0.22f || aspect > 4.2f) return false

        return true
    }

    fun lerpQuad(from: QuadPoints, to: QuadPoints, alpha: Float): QuadPoints {
        val t = alpha.coerceIn(0f, 1f)
        fun lerpPt(a: NormalizedPoint, b: NormalizedPoint) = NormalizedPoint(
            x = a.x + (b.x - a.x) * t,
            y = a.y + (b.y - a.y) * t
        )
        return QuadPoints(
            topLeft = lerpPt(from.topLeft, to.topLeft),
            topRight = lerpPt(from.topRight, to.topRight),
            bottomRight = lerpPt(from.bottomRight, to.bottomRight),
            bottomLeft = lerpPt(from.bottomLeft, to.bottomLeft)
        )
    }

    fun maxCornerDistance(a: QuadPoints, b: QuadPoints): Float {
        return maxOf(
            distance(a.topLeft, b.topLeft),
            distance(a.topRight, b.topRight),
            distance(a.bottomRight, b.bottomRight),
            distance(a.bottomLeft, b.bottomLeft)
        )
    }

    /**
     * Maps normalized [0..1] coordinates from the rotated camera buffer into normalized [0..1]
     * coordinates of a PreviewView using ScaleType.FILL_CENTER.
     */
    fun mapImageQuadToPreviewFillCenter(
        quad: QuadPoints,
        imageWidth: Int,
        imageHeight: Int,
        previewWidth: Int,
        previewHeight: Int
    ): QuadPoints {
        if (imageWidth <= 0 || imageHeight <= 0 || previewWidth <= 0 || previewHeight <= 0) {
            return quad
        }
        val imageAspect = imageWidth.toFloat() / imageHeight.toFloat()
        val previewAspect = previewWidth.toFloat() / previewHeight.toFloat()

        fun mapPt(pt: NormalizedPoint): NormalizedPoint {
            return if (imageAspect > previewAspect) {
                // Image is wider than preview -> horizontal center crop
                val visibleWidthFraction = previewAspect / imageAspect
                val offset = (1f - visibleWidthFraction) * 0.5f
                NormalizedPoint(
                    x = ((pt.x - offset) / visibleWidthFraction).coerceIn(0f, 1f),
                    y = pt.y.coerceIn(0f, 1f)
                )
            } else {
                // Image is taller than preview -> vertical center crop
                val visibleHeightFraction = imageAspect / previewAspect
                val offset = (1f - visibleHeightFraction) * 0.5f
                NormalizedPoint(
                    x = pt.x.coerceIn(0f, 1f),
                    y = ((pt.y - offset) / visibleHeightFraction).coerceIn(0f, 1f)
                )
            }
        }

        return QuadPoints(
            topLeft = mapPt(quad.topLeft),
            topRight = mapPt(quad.topRight),
            bottomRight = mapPt(quad.bottomRight),
            bottomLeft = mapPt(quad.bottomLeft)
        )
    }

    fun polygonArea(pts: List<NormalizedPoint>): Float {
        if (pts.size < 3) return 0f
        var sum = 0f
        for (i in pts.indices) {
            val j = (i + 1) % pts.size
            sum += pts[i].x * pts[j].y - pts[j].x * pts[i].y
        }
        return abs(sum) * 0.5f
    }

    private fun interiorAngleDegrees(
        a: NormalizedPoint,
        b: NormalizedPoint,
        c: NormalizedPoint
    ): Double {
        val bax = (a.x - b.x).toDouble()
        val bay = (a.y - b.y).toDouble()
        val bcx = (c.x - b.x).toDouble()
        val bcy = (c.y - b.y).toDouble()
        val mag1 = hypot(bax, bay)
        val mag2 = hypot(bcx, bcy)
        if (mag1 < 1e-5 || mag2 < 1e-5) return 0.0
        val cosTheta = ((bax * bcx + bay * bcy) / (mag1 * mag2)).coerceIn(-1.0, 1.0)
        return Math.toDegrees(acos(cosTheta))
    }

    private fun distance(a: NormalizedPoint, b: NormalizedPoint): Float {
        return hypot((a.x - b.x).toDouble(), (a.y - b.y).toDouble()).toFloat()
    }
}
