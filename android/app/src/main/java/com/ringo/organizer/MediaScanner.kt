package com.ringo.organizer

import android.content.ContentUris
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.provider.MediaStore

data class MediaItem(
    val uri: Uri,
    val displayName: String,
    val dateAdded: Long,
)

/** Scans Screenshots/DCIM via MediaStore; originals are never modified. */
object MediaScanner {
    /**
     * List images under a SAF-picked folder tree (custom input path).
     * Returns empty list if the tree URI is unreadable.
     */
    fun listImagesInTree(context: Context, treeUri: Uri): List<MediaItem> {
        val items = mutableListOf<MediaItem>()
        val flags = android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION
        try {
            context.contentResolver.takePersistableUriPermission(treeUri, flags)
        } catch (_: SecurityException) {
            // Picker already granted it for this session; continue best-effort.
        }
        collectTree(context, treeUri, items, depth = 0)
        return items.sortedByDescending { it.dateAdded }
    }

    private fun collectTree(
        context: Context, dirUri: Uri, out: MutableList<MediaItem>, depth: Int,
    ) {
        if (depth > 6) return
        val childrenUri = android.provider.DocumentsContract
            .buildChildDocumentsUriUsingTree(dirUri, android.provider.DocumentsContract.getTreeDocumentId(dirUri))
        val projection = arrayOf(
            android.provider.DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            android.provider.DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            android.provider.DocumentsContract.Document.COLUMN_MIME_TYPE,
            android.provider.DocumentsContract.Document.COLUMN_LAST_MODIFIED,
        )
        context.contentResolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
            val idCol = cursor.getColumnIndexOrThrow(android.provider.DocumentsContract.Document.COLUMN_DOCUMENT_ID)
            val nameCol = cursor.getColumnIndexOrThrow(android.provider.DocumentsContract.Document.COLUMN_DISPLAY_NAME)
            val mimeCol = cursor.getColumnIndexOrThrow(android.provider.DocumentsContract.Document.COLUMN_MIME_TYPE)
            val modCol = cursor.getColumnIndexOrThrow(android.provider.DocumentsContract.Document.COLUMN_LAST_MODIFIED)
            while (cursor.moveToNext()) {
                val docId = cursor.getString(idCol) ?: continue
                val name = cursor.getString(nameCol) ?: continue
                val mime = cursor.getString(mimeCol) ?: ""
                val childUri = android.provider.DocumentsContract.buildDocumentUriUsingTree(dirUri, docId)
                when {
                    mime == android.provider.DocumentsContract.Document.MIME_TYPE_DIR ->
                        collectTree(context, childUri, out, depth + 1)
                    mime.startsWith("image/") ->
                        out.add(MediaItem(childUri, name, cursor.getLong(modCol) / 1000))
                }
            }
        }
    }

    fun listImages(context: Context): List<MediaItem> {
        val items = mutableListOf<MediaItem>()
        val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL)
        } else {
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        }
        val projection = arrayOf(
            MediaStore.Images.Media._ID,
            MediaStore.Images.Media.DISPLAY_NAME,
            MediaStore.Images.Media.DATE_ADDED,
            MediaStore.Images.Media.RELATIVE_PATH,
        )
        val selection = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ? OR " +
            "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ?"
        val args = arrayOf("%Screenshots%", "%DCIM%")
        context.contentResolver.query(
            collection, projection, selection, args,
            "${MediaStore.Images.Media.DATE_ADDED} DESC",
        )?.use { cursor ->
            val idCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
            val nameCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
            val dateCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_ADDED)
            while (cursor.moveToNext()) {
                val id = cursor.getLong(idCol)
                items.add(
                    MediaItem(
                        uri = ContentUris.withAppendedId(collection, id),
                        displayName = cursor.getString(nameCol) ?: "image_$id.jpg",
                        dateAdded = cursor.getLong(dateCol),
                    )
                )
            }
        }
        return items
    }

    fun loadBitmap(context: Context, uri: Uri): Bitmap? {
        context.contentResolver.openInputStream(uri)?.use { input ->
            return BitmapFactory.decodeStream(input)
        }
        return null
    }
}
