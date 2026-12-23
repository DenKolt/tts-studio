package com.ttsstudio.sileroreader

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.IBinder
import android.support.v4.media.MediaMetadataCompat
import android.support.v4.media.session.MediaSessionCompat
import android.support.v4.media.session.PlaybackStateCompat
import androidx.core.app.NotificationCompat
import androidx.media.app.NotificationCompat as MediaNotificationCompat
import androidx.media.session.MediaButtonReceiver

class MediaForegroundService : Service() {

    companion object {
        const val CHANNEL_ID = "silero_reader_playback"
        const val NOTIF_ID = 101
        const val ACTION_UPDATE = "com.ttsstudio.sileroreader.UPDATE"
        const val ACTION_MEDIA_CMD = "com.ttsstudio.sileroreader.MEDIA_CMD"
        const val ACTION_PREV = "com.ttsstudio.sileroreader.PREV"
        const val ACTION_TOGGLE = "com.ttsstudio.sileroreader.TOGGLE"
        const val ACTION_NEXT = "com.ttsstudio.sileroreader.NEXT"
        const val ACTION_STOP = "com.ttsstudio.sileroreader.STOP"
        const val EXTRA_TITLE = "title"
        const val EXTRA_ARTIST = "artist"
        const val EXTRA_ALBUM = "album"
        const val EXTRA_PLAYING = "playing"
        const val EXTRA_CMD = "cmd"
    }

    private lateinit var mediaSession: MediaSessionCompat
    private lateinit var audioManager: AudioManager
    private var focusRequest: AudioFocusRequest? = null
    private var curTitle = "Silero Live Reader"
    private var curArtist = "Silero v5_6_ru"
    private var curAlbum = ""
    private var isPlaying = false

    override fun onCreate() {
        super.onCreate()
        createChannel()
        audioManager = getSystemService(AUDIO_SERVICE) as AudioManager

        mediaSession = MediaSessionCompat(this, "SileroReaderSession").apply {
            setFlags(
                MediaSessionCompat.FLAG_HANDLES_MEDIA_BUTTONS or
                    MediaSessionCompat.FLAG_HANDLES_TRANSPORT_CONTROLS
            )
            setCallback(object : MediaSessionCompat.Callback() {
                override fun onPlay() = dispatchCmd("play")
                override fun onPause() = dispatchCmd("pause")
                override fun onSkipToNext() = dispatchCmd("next")
                override fun onSkipToPrevious() = dispatchCmd("prev")
                override fun onStop() {
                    dispatchCmd("stop")
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
            })
            isActive = true
        }
        startForeground(NOTIF_ID, buildNotification())
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent != null) {
            MediaButtonReceiver.handleIntent(mediaSession, intent)
            when (intent.action) {
                ACTION_UPDATE -> {
                    curTitle = intent.getStringExtra(EXTRA_TITLE) ?: curTitle
                    curArtist = intent.getStringExtra(EXTRA_ARTIST) ?: curArtist
                    curAlbum = intent.getStringExtra(EXTRA_ALBUM) ?: curAlbum
                    isPlaying = intent.getBooleanExtra(EXTRA_PLAYING, isPlaying)
                    if (isPlaying) requestMediaFocus()
                    updateSessionAndNotif()
                }
                ACTION_PREV -> dispatchCmd("prev")
                ACTION_TOGGLE -> dispatchCmd("toggle")
                ACTION_NEXT -> dispatchCmd("next")
                ACTION_STOP -> {
                    dispatchCmd("stop")
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
            }
        }
        return START_STICKY
    }

    private fun dispatchCmd(cmd: String) {
        val b = Intent(ACTION_MEDIA_CMD).apply {
            setPackage(packageName)
            putExtra(EXTRA_CMD, cmd)
        }
        sendBroadcast(b)
    }

    private fun updateSessionAndNotif() {
        val state = if (isPlaying) PlaybackStateCompat.STATE_PLAYING else PlaybackStateCompat.STATE_PAUSED
        val actions = (
            PlaybackStateCompat.ACTION_PLAY or
                PlaybackStateCompat.ACTION_PAUSE or
                PlaybackStateCompat.ACTION_PLAY_PAUSE or
                PlaybackStateCompat.ACTION_SKIP_TO_NEXT or
                PlaybackStateCompat.ACTION_SKIP_TO_PREVIOUS or
                PlaybackStateCompat.ACTION_STOP
            )
        mediaSession.setPlaybackState(
            PlaybackStateCompat.Builder()
                .setActions(actions)
                .setState(state, PlaybackStateCompat.PLAYBACK_POSITION_UNKNOWN, if (isPlaying) 1f else 0f)
                .build()
        )
        mediaSession.setMetadata(
            MediaMetadataCompat.Builder()
                .putString(MediaMetadataCompat.METADATA_KEY_TITLE, curTitle)
                .putString(MediaMetadataCompat.METADATA_KEY_ARTIST, curArtist)
                .putString(MediaMetadataCompat.METADATA_KEY_ALBUM, curAlbum)
                .build()
        )
        val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIF_ID, buildNotification())
    }

    private fun pendingService(action: String, code: Int): PendingIntent {
        val i = Intent(this, MediaForegroundService::class.java).apply { this.action = action }
        return PendingIntent.getService(
            this, code, i,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val toggleIcon = if (isPlaying) android.R.drawable.ic_media_pause else android.R.drawable.ic_media_play
        val toggleText = if (isPlaying) "Пауза" else "Читать"

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(curTitle)
            .setContentText(if (curAlbum.isNotBlank()) "$curArtist • $curAlbum" else curArtist)
            .setContentIntent(openIntent)
            .setOngoing(isPlaying)
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .addAction(android.R.drawable.ic_media_previous, "Пред.", pendingService(ACTION_PREV, 1))
            .addAction(toggleIcon, toggleText, pendingService(ACTION_TOGGLE, 2))
            .addAction(android.R.drawable.ic_media_next, "След.", pendingService(ACTION_NEXT, 3))
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Стоп", pendingService(ACTION_STOP, 4))
            .setStyle(
                MediaNotificationCompat.MediaStyle()
                    .setMediaSession(mediaSession.sessionToken)
                    .setShowActionsInCompactView(0, 1, 2)
            )
            .build()
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "Воспроизведение Silero Reader",
                NotificationManager.IMPORTANCE_LOW
            ).apply { setShowBadge(false) }
            val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
            nm.createNotificationChannel(ch)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun requestMediaFocus() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            if (focusRequest == null) {
                val attrs = AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
                focusRequest = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                    .setAudioAttributes(attrs)
                    .setWillPauseWhenDucked(false)
                    .setOnAudioFocusChangeListener { change ->
                        if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT || change == AudioManager.AUDIOFOCUS_LOSS) {
                            dispatchCmd("pause")
                        }
                    }
                    .build()
            }
            focusRequest?.let { audioManager.requestAudioFocus(it) }
        }
    }

    private fun abandonMediaFocus() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            focusRequest?.let { audioManager.abandonAudioFocusRequest(it) }
        }
    }

    private fun shutdownTermux() {
        Thread {
            try {
                val conn = (java.net.URL("http://127.0.0.1:8080/api/shutdown").openConnection() as java.net.HttpURLConnection).apply {
                    connectTimeout = 800
                    readTimeout = 800
                    requestMethod = "POST"
                    doOutput = true
                }
                conn.outputStream.use { it.write("{}".toByteArray()) }
                conn.responseCode
                conn.disconnect()
            } catch (_: Exception) {
            }
        }.start()
        try {
            val stopCmd = "export PREFIX=/data/data/com.termux/files/usr; " +
                "export PATH=\$PREFIX/bin:\$PATH; " +
                "pkill -9 -f silero_web_reader.py 2>/dev/null; " +
                "pkill -9 -f proot 2>/dev/null; " +
                "termux-wake-unlock 2>/dev/null; " +
                "am startservice --user 0 -n com.termux/.app.TermuxService -a com.termux.service_stop 2>/dev/null || true"
            val intent = Intent("com.termux.RUN_COMMAND").apply {
                setClassName("com.termux", "com.termux.app.RunCommandService")
                putExtra("com.termux.RUN_COMMAND_PATH", "/data/data/com.termux/files/usr/bin/bash")
                putExtra("com.termux.RUN_COMMAND_ARGUMENTS", arrayOf("-c", stopCmd))
                putExtra("com.termux.RUN_COMMAND_WORKDIR", "/data/data/com.termux/files/home")
                putExtra("com.termux.RUN_COMMAND_BACKGROUND", true)
                putExtra("com.termux.RUN_COMMAND_SESSION_ACTION", "0")
            }
            startService(intent)
        } catch (_: Exception) {
        }
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        abandonMediaFocus()
        shutdownTermux()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        abandonMediaFocus()
        mediaSession.isActive = false
        mediaSession.release()
        super.onDestroy()
    }
}
