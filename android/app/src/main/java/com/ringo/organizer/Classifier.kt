package com.ringo.organizer

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.sqrt

data class Classification(
    val label: String,
    val folder: String,
    val confidence: Float,
    val margin: Float,
    val scores: Map<String, Float>,
)

/**
 * On-device CLIP image tower (ONNX) + V7 blend math, mirroring
 * classify_v3.py: zero-shot mean-prototype cosine (temperature-calibrated)
 * blended with centroid few-shot probs, then the review gate.
 */
class Classifier(context: Context, private val bundle: ModelBundle) {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val modelFile = copyAssetToCache(context, "clip_image_tower_int8.onnx")
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(4)
        session = env.createSession(modelFile.absolutePath, opts)
    }

    fun embed(bitmap: Bitmap): FloatArray {
        val input = preprocess(bitmap)
        val shape = longArrayOf(1, 3, 224, 224)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
            val out = session.run(mapOf("pixel_values" to tensor))
            @Suppress("UNCHECKED_CAST")
            val result = out[0].value as Array<FloatArray>
            val vec = result[0]
            var norm = 0f
            for (v in vec) norm += v * v
            norm = sqrt(norm)
            if (norm > 0f) for (i in vec.indices) vec[i] /= norm
            return vec
        }
    }

    fun classify(bitmap: Bitmap): Classification {
        val x = embed(bitmap)
        val cats = bundle.categories
        val zeroLogits = FloatArray(cats.size)
        for (c in cats.indices) {
            var dot = 0f
            val proto = bundle.textPrototypes[c]
            for (i in x.indices) dot += proto[i] * x[i]
            zeroLogits[c] = bundle.logitScale * dot / bundle.softmaxTemperature
        }
        val zero = softmax(zeroLogits)

        val fewRaw = FloatArray(cats.size)
        val centLogits = FloatArray(cats.size)
        for (c in cats.indices) {
            var dot = 0f
            val cent = bundle.centroids[c]
            for (i in x.indices) dot += cent[i] * x[i]
            centLogits[c] = dot / bundle.centroidTemp
        }
        val centProbsAll = softmax(centLogits)
        var centSum = 0f
        for (c in cats.indices) if (bundle.hasCentroid[c]) centSum += centProbsAll[c]
        if (centSum > 0f) {
            for (c in cats.indices) {
                if (bundle.hasCentroid[c]) fewRaw[c] = centProbsAll[c] / centSum
            }
        }

        val fused = FloatArray(cats.size)
        var total = 0f
        for (c in cats.indices) {
            fused[c] = bundle.blendWeight * fewRaw[c] +
                (1f - bundle.blendWeight) * zero[c]
            total += fused[c]
        }
        if (total > 0f) for (c in cats.indices) fused[c] /= total

        val order = cats.indices.sortedByDescending { fused[it] }
        val top = order[0]
        val second = if (order.size > 1) fused[order[1]] else 0f
        val confidence = fused[top]
        val margin = confidence - second
        val label = cats[top]
        val folder = if (confidence < bundle.reviewThreshold || margin < bundle.reviewMargin) {
            "_Review"
        } else {
            bundle.folderFor(label)
        }
        val scores = cats.indices.associate { cats[it] to fused[it] }
        return Classification(label, folder, confidence, margin, scores)
    }

    private fun preprocess(bitmap: Bitmap): FloatArray {
        val resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true)
        val pixels = IntArray(224 * 224)
        resized.getPixels(pixels, 0, 224, 0, 0, 224, 224)
        val out = FloatArray(3 * 224 * 224)
        val mean = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val std = floatArrayOf(0.26862954f, 0.26130258f, 0.2757771f)
        for (i in pixels.indices) {
            val p = pixels[i]
            out[i] = (((p shr 16) and 0xFF) / 255f - mean[0]) / std[0]
            out[224 * 224 + i] = (((p shr 8) and 0xFF) / 255f - mean[1]) / std[1]
            out[2 * 224 * 224 + i] = ((p and 0xFF) / 255f - mean[2]) / std[2]
        }
        return out
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val max = logits.maxOrNull() ?: 0f
        var sum = 0f
        val out = FloatArray(logits.size)
        for (i in logits.indices) {
            out[i] = exp((logits[i] - max).toDouble()).toFloat()
            sum += out[i]
        }
        if (sum > 0f) for (i in out.indices) out[i] /= sum
        return out
    }

    private fun copyAssetToCache(context: Context, name: String): File {
        val out = File(context.cacheDir, name)
        if (!out.exists() || out.length() == 0L) {
            context.assets.open(name).use { input ->
                out.outputStream().use { input.copyTo(it) }
            }
        }
        return out
    }
}
