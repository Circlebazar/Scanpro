package com.example

import com.example.data.local.DocumentEntity
import com.example.data.local.FolderEntity
import com.example.data.local.toEntity
import com.example.domain.model.NormalizedPoint
import com.example.domain.model.OcrScript
import com.example.domain.model.PdfPageSize
import com.example.domain.model.QuadPoints
import com.example.domain.model.ScanFilter
import com.example.domain.model.ScanMode
import com.example.domain.model.ScannedDocument
import com.example.service.scanner.DetectionQualityState
import com.example.service.scanner.DocumentStabilityTracker
import com.example.service.scanner.QuadGeometry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScanProUnitTest {

    @Test
    fun entityDomainRoundTrip_preservesAllDocumentFields() {
        val domain = ScannedDocument(
            id = 42L,
            title = "Tax Invoice 2026",
            pdfPath = "/data/user/0/com.aistudio.scanpro.kqmrtx/files/documents/tax.pdf",
            thumbnailPath = "/data/user/0/com.aistudio.scanpro.kqmrtx/files/thumbnails/tax.jpg",
            pageCount = 3,
            fileSizeBytes = 245_120L,
            folderId = 7L,
            scanMode = ScanMode.RECEIPT,
            isFavorite = true,
            ocrText = "Subtotal $120.00\nTax $12.00",
            ocrScript = OcrScript.LATIN,
            createdAt = 1_700_000_000_000L,
            updatedAt = 1_700_000_005_000L
        )

        val entity: DocumentEntity = domain.toEntity()
        val restored = entity.toDomain()
        assertEquals(domain, restored)
    }

    @Test
    fun folderEntity_mapsToDomain() {
        val entity = FolderEntity(id = 5L, name = "Travel Passports", createdAt = 123456L)
        val domain = entity.toDomain()
        assertEquals(5L, domain.id)
        assertEquals("Travel Passports", domain.name)
        assertEquals(123456L, domain.createdAt)
    }

    @Test
    fun quadGeometry_ordersScrambledCornersAndValidatesRectangularDocument() {
        val scrambled = listOf(
            NormalizedPoint(0.85f, 0.88f), // BR
            NormalizedPoint(0.14f, 0.12f), // TL
            NormalizedPoint(0.12f, 0.86f), // BL
            NormalizedPoint(0.88f, 0.14f)  // TR
        )
        val ordered = QuadGeometry.orderCorners(scrambled)
        assertNotNull(ordered)
        assertEquals(0.14f, ordered!!.topLeft.x, 0.001f)
        assertEquals(0.88f, ordered.topRight.x, 0.001f)
        assertEquals(0.85f, ordered.bottomRight.x, 0.001f)
        assertEquals(0.12f, ordered.bottomLeft.x, 0.001f)
        assertTrue(QuadGeometry.validateDocumentQuad(ordered))
    }

    @Test
    fun quadGeometry_rejectsTinyOrSeverelyDistortedBackgroundContours() {
        val tinyQuad = QuadPoints(
            topLeft = NormalizedPoint(0.42f, 0.42f),
            topRight = NormalizedPoint(0.55f, 0.42f),
            bottomRight = NormalizedPoint(0.55f, 0.55f),
            bottomLeft = NormalizedPoint(0.42f, 0.55f)
        )
        assertFalse(QuadGeometry.validateDocumentQuad(tinyQuad))

        val collapsedBowtie = QuadPoints(
            topLeft = NormalizedPoint(0.1f, 0.1f),
            topRight = NormalizedPoint(0.9f, 0.9f),
            bottomRight = NormalizedPoint(0.9f, 0.1f),
            bottomLeft = NormalizedPoint(0.1f, 0.9f)
        )
        assertFalse(QuadGeometry.validateDocumentQuad(collapsedBowtie))
    }

    @Test
    fun quadGeometry_mapsImageCoordinatesToFillCenterPreview() {
        val imageQuad = QuadPoints(
            topLeft = NormalizedPoint(0.25f, 0.2f),
            topRight = NormalizedPoint(0.75f, 0.2f),
            bottomRight = NormalizedPoint(0.75f, 0.8f),
            bottomLeft = NormalizedPoint(0.25f, 0.8f)
        )
        // Image 4:3 (1200x900) inside narrower 9:16 (1080x1920) preview crops horizontally
        val mapped = QuadGeometry.mapImageQuadToPreviewFillCenter(
            quad = imageQuad,
            imageWidth = 1200,
            imageHeight = 900,
            previewWidth = 1080,
            previewHeight = 1920
        )
        assertTrue(mapped.topLeft.x < 0.25f)
        assertTrue(mapped.topRight.x > 0.75f)
        assertEquals(0.2f, mapped.topLeft.y, 0.001f)
    }

    @Test
    fun stabilityTracker_handlesLowLightBlurMovementAndAutoCapture() {
        val tracker = DocumentStabilityTracker(
            minBrightness = 40.0,
            minSharpnessVariance = 35.0,
            maxStableDelta = 0.03f,
            requiredStableMs = 1000L,
            captureCooldownMs = 2000L
        )
        val steadyQuad = QuadPoints(
            topLeft = NormalizedPoint(0.12f, 0.14f),
            topRight = NormalizedPoint(0.88f, 0.14f),
            bottomRight = NormalizedPoint(0.88f, 0.86f),
            bottomLeft = NormalizedPoint(0.12f, 0.86f)
        )

        // Low light blocks auto capture
        val lowLight = tracker.update(steadyQuad, brightness = 20.0, sharpnessVariance = 90.0, autoCaptureEnabled = true, nowMs = 100L)
        assertEquals(DetectionQualityState.LOW_LIGHT, lowLight.qualityState)
        assertFalse(lowLight.shouldAutoCapture)

        // Blurry frame blocks auto capture
        val blurry = tracker.update(steadyQuad, brightness = 120.0, sharpnessVariance = 15.0, autoCaptureEnabled = true, nowMs = 200L)
        assertEquals(DetectionQualityState.BLURRY, blurry.qualityState)
        assertFalse(blurry.shouldAutoCapture)

        // Steady clear sequence builds stability and triggers auto capture after 1000ms
        val firstSteady = tracker.update(steadyQuad, brightness = 130.0, sharpnessVariance = 95.0, autoCaptureEnabled = true, nowMs = 3000L)
        assertEquals(DetectionQualityState.ALIGNING, firstSteady.qualityState)
        assertFalse(firstSteady.shouldAutoCapture)

        val midSteady = tracker.update(steadyQuad, brightness = 130.0, sharpnessVariance = 95.0, autoCaptureEnabled = true, nowMs = 3550L)
        assertEquals(DetectionQualityState.STABILIZING, midSteady.qualityState)
        assertTrue(midSteady.stabilityProgress > 0.4f)
        assertFalse(midSteady.shouldAutoCapture)

        val locked = tracker.update(steadyQuad, brightness = 130.0, sharpnessVariance = 95.0, autoCaptureEnabled = true, nowMs = 4050L)
        assertEquals(DetectionQualityState.LOCKED, locked.qualityState)
        assertTrue(locked.shouldAutoCapture)

        // 3 missed frames clear the overlay so no ghost rectangle stays on screen
        tracker.update(null, brightness = 120.0, sharpnessVariance = 80.0, autoCaptureEnabled = true, nowMs = 4200L)
        tracker.update(null, brightness = 120.0, sharpnessVariance = 80.0, autoCaptureEnabled = true, nowMs = 4350L)
        val cleared = tracker.update(null, brightness = 120.0, sharpnessVariance = 80.0, autoCaptureEnabled = true, nowMs = 4500L)
        assertNull(cleared.smoothedQuad)
        assertEquals(DetectionQualityState.NO_DOCUMENT, cleared.qualityState)
    }

    @Test
    fun pdfPageSizeAndOcrScripts_haveExpectedDimensionsAndCount() {
        assertEquals(595, PdfPageSize.A4.widthPoints)
        assertEquals(842, PdfPageSize.A4.heightPoints)
        assertEquals(612, PdfPageSize.LETTER.widthPoints)
        assertEquals(792, PdfPageSize.LETTER.heightPoints)
        assertEquals(5, OcrScript.entries.size)
        assertEquals(4, ScanFilter.entries.size)
        assertEquals(4, ScanMode.entries.size)
    }
}
