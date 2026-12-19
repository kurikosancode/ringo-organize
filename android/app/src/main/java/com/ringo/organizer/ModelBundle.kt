package com.ringo.organizer

import android.content.Context
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipInputStream

/**
 * Loads ringo_model_bundle.npz (written by export_android_model.py):
 * categories, text prototypes, centroids, blend calibration.
 * Minimal .npz/.npy reader (stored + deflated entries, float32).
 */
class ModelBundle(
    val categories: List<String>,
    val textPrototypes: Array<FloatArray>,   // [C][512]
    val centroids: Array<FloatArray>,        // [C][512]
    val hasCentroid: BooleanArray,
    val logitScale: Float,
    val softmaxTemperature: Float,
    val centroidTemp: Float,
    val blendWeight: Float,
    val reviewThreshold: Float,
    val reviewMargin: Float,
) {
    fun folderFor(category: String): String =
        if (category == "School/Code") "School and Code" else category

    companion object {
        fun load(context: Context): ModelBundle {
            val bytes = copyAssetToCache(context, "ringo_model_bundle.npz")
            val entries = readNpz(bytes)
            val categories = (entries["categories"]?.let { readStringArray(it) } ?: emptyList())
            val dim = 512
            val c = categories.size
            val textP = entries["text_prototypes"]?.let { readFloatMatrix(it, c, dim) }
                ?: Array(c) { FloatArray(dim) }
            val centroids = entries["centroids"]?.let { readFloatMatrix(it, c, dim) }
                ?: Array(c) { FloatArray(dim) }
            val hasCent = entries["has_centroid"]?.let { readBoolArray(it, c) }
                ?: BooleanArray(c)
            fun f32(name: String, default: Float): Float =
                entries[name]?.let { readFloatArray(it).firstOrNull() } ?: default
            return ModelBundle(
                categories = categories,
                textPrototypes = textP,
                centroids = centroids,
                hasCentroid = hasCent,
                logitScale = f32("logit_scale", 100f),
                softmaxTemperature = f32("softmax_temperature", 3f),
                centroidTemp = f32("centroid_temp", 0.05f),
                blendWeight = f32("blend_weight", 0.5f),
                reviewThreshold = f32("review_threshold", 0.20f),
                reviewMargin = f32("review_margin", 0.05f),
            )
        }

        private fun copyAssetToCache(context: Context, name: String): ByteArray {
            val out = File(context.cacheDir, name)
            if (!out.exists() || out.length() == 0L) {
                context.assets.open(name).use { input ->
                    out.outputStream().use { input.copyTo(it) }
                }
            }
            return out.readBytes()
        }

        private fun readNpz(bytes: ByteArray): Map<String, ByteArray> {
            val result = HashMap<String, ByteArray>()
            ZipInputStream(bytes.inputStream()).use { zip ->
                var entry = zip.nextEntry
                while (entry != null) {
                    val name = entry.name.removeSuffix(".npy")
                    result[name] = zip.readBytes()
                    zip.closeEntry()
                    entry = zip.nextEntry
                }
            }
            return result
        }

        /** Skip the .npy header; return the raw data bytes. */
        private fun dataBytes(npy: ByteArray): ByteArray {
            require(npy.size > 10 && npy[0] == 0x93.toByte() && npy[1] == 'N'.code.toByte())
            // .npy format: magic(6) + version major(1) + version minor(1),
            // then header length: uint16 LE for v1.0, uint32 LE for v2.0+.
            val major = npy[6].toInt() and 0xFF
            val headerLen: Int
            val headerSize: Int
            if (major == 1) {
                headerLen = (npy[8].toInt() and 0xFF) or
                    ((npy[9].toInt() and 0xFF) shl 8)
                headerSize = 10
            } else {
                headerLen = (npy[8].toInt() and 0xFF) or
                    ((npy[9].toInt() and 0xFF) shl 8) or
                    ((npy[10].toInt() and 0xFF) shl 16) or
                    ((npy[11].toInt() and 0xFF) shl 24)
                headerSize = 12
            }
            val offset = headerSize + headerLen
            require(offset <= npy.size) {
                "corrupt .npy header: offset $offset > file size ${npy.size}"
            }
            return npy.copyOfRange(offset, npy.size)
        }

        private fun readFloatArray(npy: ByteArray): FloatArray {
            val data = dataBytes(npy)
            val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            val out = FloatArray(data.size / 4)
            buf.asFloatBuffer().get(out)
            return out
        }

        private fun readFloatMatrix(npy: ByteArray, rows: Int, cols: Int): Array<FloatArray> {
            val flat = readFloatArray(npy)
            return Array(rows) { r -> flat.copyOfRange(r * cols, (r + 1) * cols) }
        }

        private fun readBoolArray(npy: ByteArray, size: Int): BooleanArray {
            val data = dataBytes(npy)
            return BooleanArray(size) { i -> i < data.size && data[i].toInt() != 0 }
        }

        private fun readStringArray(npy: ByteArray): List<String> {
            // <U11 strings are stored as UTF-32LE code units.
            val data = dataBytes(npy)
            val unit = 11 * 4
            val count = data.size / unit
            val out = ArrayList<String>(count)
            for (i in 0 until count) {
                val sb = StringBuilder()
                for (u in 0 until 11) {
                    val off = i * unit + u * 4
                    val code = (data[off].toInt() and 0xFF) or
                        ((data[off + 1].toInt() and 0xFF) shl 8) or
                        ((data[off + 2].toInt() and 0xFF) shl 16) or
                        ((data[off + 3].toInt() and 0xFF) shl 24)
                    if (code == 0) break
                    sb.append(code.toChar())
                }
                out.add(sb.toString())
            }
            return out
        }
    }
}
