package com.ttsstudio.sileroreader

import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.view.View
import android.webkit.JavascriptInterface
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

class MainActivity : AppCompatActivity() {

    private val serverUrl = "http://127.0.0.1:8080"
    private val termuxPkg = "com.termux"
    private val termuxRunPerm = "com.termux.permission.RUN_COMMAND"
    private val termuxApkUrl =
        "https://github.com/termux/termux-app/releases/download/v0.118.3/termux-app_v0.118.3+github-debug_arm64-v8a.apk"

    private lateinit var webView: WebView
    private lateinit var loadingOverlay: LinearLayout
    private lateinit var splashProgress: ProgressBar
    private lateinit var tvStatus: TextView
    private lateinit var btnRetry: Button
    private lateinit var btnOpenWizard: Button

    // Setup wizard views
    private lateinit var wizardOverlay: ScrollView
    private lateinit var tvStep1Status: TextView
    private lateinit var pbTermuxDl: ProgressBar
    private lateinit var btnInstallTermux: Button
    private lateinit var tvStep2Status: TextView
    private lateinit var btnGrantRunCmd: Button
    private lateinit var btnTermuxOverlay: Button
    private lateinit var btnBatterySettings: Button
    private lateinit var tvStep3Status: TextView
    private lateinit var btnRunBootstrap: Button
    private lateinit var btnCopyCmd: Button
    private lateinit var btnLaunchReader: Button
    private lateinit var tvWizardLog: TextView

    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var loaded = false

    private val fileChooserLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        val cb = fileCallback
        fileCallback = null
        cb?.onReceiveValue(if (uri != null) arrayOf(uri) else null)
    }

    private val mediaCmdReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val cmd = intent?.getStringExtra(MediaForegroundService.EXTRA_CMD) ?: return
            webView.post {
                webView.evaluateJavascript(
                    "if(window.androidMediaAction){window.androidMediaAction('$cmd');}",
                    null
                )
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        volumeControlStream = AudioManager.STREAM_MUSIC
        setContentView(R.layout.activity_main)

        webView = findViewById(R.id.webView)
        loadingOverlay = findViewById(R.id.loadingOverlay)
        splashProgress = findViewById(R.id.splashProgress)
        tvStatus = findViewById(R.id.tvSplashStatus)
        btnRetry = findViewById(R.id.btnRetry)
        btnOpenWizard = findViewById(R.id.btnOpenWizard)

        wizardOverlay = findViewById(R.id.wizardOverlay)
        tvStep1Status = findViewById(R.id.tvStep1Status)
        pbTermuxDl = findViewById(R.id.pbTermuxDl)
        btnInstallTermux = findViewById(R.id.btnInstallTermux)
        tvStep2Status = findViewById(R.id.tvStep2Status)
        btnGrantRunCmd = findViewById(R.id.btnGrantRunCmd)
        btnTermuxOverlay = findViewById(R.id.btnTermuxOverlay)
        btnBatterySettings = findViewById(R.id.btnBatterySettings)
        tvStep3Status = findViewById(R.id.tvStep3Status)
        btnRunBootstrap = findViewById(R.id.btnRunBootstrap)
        btnCopyCmd = findViewById(R.id.btnCopyCmd)
        btnLaunchReader = findViewById(R.id.btnLaunchReader)
        tvWizardLog = findViewById(R.id.tvWizardLog)

        val filter = IntentFilter(MediaForegroundService.ACTION_MEDIA_CMD)
        ContextCompat.registerReceiver(this, mediaCmdReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)

        webView.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            mediaPlaybackRequiresUserGesture = false
            mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            allowFileAccess = true
            cacheMode = WebSettings.LOAD_DEFAULT
        }
        webView.addJavascriptInterface(AndroidBridge(), "AndroidBridge")
        webView.webViewClient = object : WebViewClient() {
            override fun onPageFinished(view: WebView?, url: String?) {
                if (url?.startsWith(serverUrl) == true) {
                    loaded = true
                    loadingOverlay.visibility = View.GONE
                    wizardOverlay.visibility = View.GONE
                }
            }
        }
        webView.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(
                wv: WebView?,
                callback: ValueCallback<Array<Uri>>?,
                params: FileChooserParams?
            ): Boolean {
                fileCallback?.onReceiveValue(null)
                fileCallback = callback
                fileChooserLauncher.launch("*/*")
                return true
            }
        }

        btnRetry.setOnClickListener {
            btnRetry.visibility = View.GONE
            btnOpenWizard.visibility = View.GONE
            splashProgress.visibility = View.VISIBLE
            tryStartTermuxServer()
            waitForServerAndLoad()
        }
        btnOpenWizard.setOnClickListener { showWizard() }

        setupWizardButtons()

        // Smart startup: if Termux is missing or RUN_COMMAND missing -> open Setup Wizard directly
        if (!isTermuxInstalled() || !hasRunCommandPermission()) {
            showWizard()
        } else {
            waitForServerAndLoad(autoKickTermux = true)
        }
    }

    override fun onResume() {
        super.onResume()
        if (wizardOverlay.visibility == View.VISIBLE) {
            refreshWizardState()
        }
    }

    private fun isTermuxInstalled(): Boolean {
        return try {
            packageManager.getPackageInfo(termuxPkg, 0)
            true
        } catch (_: Exception) {
            false
        }
    }

    private fun hasRunCommandPermission(): Boolean {
        return ContextCompat.checkSelfPermission(this, termuxRunPerm) == PackageManager.PERMISSION_GRANTED
    }

    private fun hasNotifPermission(): Boolean {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(this, android.Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
    }

    private fun showWizard() {
        loadingOverlay.visibility = View.GONE
        wizardOverlay.visibility = View.VISIBLE
        refreshWizardState()
    }

    private fun refreshWizardState() {
        val tOk = isTermuxInstalled()
        tvStep1Status.text = if (tOk) "✅ Termux установлен" else "❌ Termux не найден — нажмите кнопку ниже"
        tvStep1Status.setTextColor(if (tOk) 0xFF4ADE80.toInt() else 0xFFF87171.toInt())
        btnInstallTermux.text = if (tOk) "Termux уже установлен (переустановить)" else "Скачать и установить Termux"

        val rcOk = hasRunCommandPermission()
        val ntOk = hasNotifPermission()
        tvStep2Status.text = "RUN_COMMAND: ${if (rcOk) "✅" else "❌"}   Уведомления: ${if (ntOk) "✅" else "❌"}"
        btnGrantRunCmd.backgroundTintList = android.content.res.ColorStateList.valueOf(
            if (rcOk && ntOk) 0xFF15803D.toInt() else 0xFF334155.toInt()
        )
    }

    private fun setupWizardButtons() {
        btnInstallTermux.setOnClickListener { downloadAndInstallTermux() }

        btnGrantRunCmd.setOnClickListener {
            val perms = mutableListOf<String>()
            if (isTermuxInstalled() && !hasRunCommandPermission()) perms.add(termuxRunPerm)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && !hasNotifPermission()) {
                perms.add(android.Manifest.permission.POST_NOTIFICATIONS)
            }
            if (perms.isNotEmpty()) {
                requestPermissions(perms.toTypedArray(), 42)
            } else {
                refreshWizardState()
                Toast.makeText(this, "Все запрошенные разрешения выданы", Toast.LENGTH_SHORT).show()
            }
        }

        btnTermuxOverlay.setOnClickListener {
            try {
                val i = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$termuxPkg"))
                startActivity(i)
            } catch (_: Exception) {
                openAppSettings(termuxPkg)
            }
        }

        btnBatterySettings.setOnClickListener {
            openAppSettings(termuxPkg)
        }

        btnRunBootstrap.setOnClickListener {
            if (!isTermuxInstalled()) {
                Toast.makeText(this, "Сначала установите Termux (шаг 1)", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val bootDir = extractBootstrapAssets()
            if (bootDir == null) {
                tvWizardLog.text = "Не удалось распаковать файлы установки."
                return@setOnClickListener
            }
            val scriptPath = "${bootDir.absolutePath}/bootstrap_install.sh"
            val launched = tryRunBootstrapInTermux(bootDir.absolutePath, scriptPath)
            if (launched) {
                tvStep3Status.text = "⏳ Установка запущена в Termux. Дождитесь «ГОТОВО!», затем вернитесь сюда."
                tvWizardLog.text = "Если Termux написал про allow-external-apps — нажмите «Скопировать команду» и вставьте её в Termux."
            } else {
                copyBootstrapCommand(bootDir.absolutePath)
            }
        }

        btnCopyCmd.setOnClickListener {
            val bootDir = extractBootstrapAssets() ?: return@setOnClickListener
            copyBootstrapCommand(bootDir.absolutePath)
            openTermuxApp()
        }

        btnLaunchReader.setOnClickListener {
            wizardOverlay.visibility = View.GONE
            loadingOverlay.visibility = View.VISIBLE
            splashProgress.visibility = View.VISIBLE
            btnRetry.visibility = View.GONE
            btnOpenWizard.visibility = View.GONE
            waitForServerAndLoad(autoKickTermux = true)
        }
    }

    private fun openAppSettings(pkg: String) {
        try {
            val i = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$pkg"))
            startActivity(i)
        } catch (_: Exception) {
            Toast.makeText(this, "Откройте Настройки → Приложения → $pkg", Toast.LENGTH_LONG).show()
        }
    }

    private fun openTermuxApp() {
        try {
            val i = packageManager.getLaunchIntentForPackage(termuxPkg)
            if (i != null) startActivity(i)
        } catch (_: Exception) {
        }
    }

    private fun extractBootstrapAssets(): File? {
        return try {
            val dl = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            val targetDir = File(dl, "silero_bootstrap")
            if (!targetDir.exists()) targetDir.mkdirs()
            val files = listOf("silero_web_reader.py", "Silero_Reader.sh", "bootstrap_install.sh")
            for (name in files) {
                val outFile = File(targetDir, name)
                assets.open(name).use { inp ->
                    FileOutputStream(outFile).use { out -> inp.copyTo(out) }
                }
            }
            tvWizardLog.text = "Файлы распакованы в: ${targetDir.absolutePath}"
            targetDir
        } catch (e: Exception) {
            // Fallback to app external files dir
            try {
                val fallback = File(getExternalFilesDir(null), "silero_bootstrap")
                fallback.mkdirs()
                for (name in listOf("silero_web_reader.py", "Silero_Reader.sh", "bootstrap_install.sh")) {
                    assets.open(name).use { inp ->
                        FileOutputStream(File(fallback, name)).use { out -> inp.copyTo(out) }
                    }
                }
                fallback
            } catch (_: Exception) {
                tvWizardLog.text = "Ошибка распаковки: ${e.message}"
                null
            }
        }
    }

    private fun copyBootstrapCommand(bootDirPath: String) {
        val cmd = "termux-setup-storage; mkdir -p ~/.termux && grep -q '^allow-external-apps *= *true' ~/.termux/termux.properties 2>/dev/null || echo 'allow-external-apps = true' >> ~/.termux/termux.properties; termux-reload-settings 2>/dev/null; bash \"$bootDirPath/bootstrap_install.sh\" \"$bootDirPath\""
        val cm = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Silero Setup", cmd))
        tvWizardLog.text = "Команда скопирована! Вставьте её в Termux (долгое нажатие → Paste → Enter)."
        Toast.makeText(this, "Команда скопирована в буфер обмена", Toast.LENGTH_LONG).show()
    }

    private fun tryRunBootstrapInTermux(bootDirPath: String, scriptPath: String): Boolean {
        return try {
            val intent = Intent("com.termux.RUN_COMMAND").apply {
                setClassName(termuxPkg, "com.termux.app.RunCommandService")
                putExtra("com.termux.RUN_COMMAND_PATH", "/data/data/com.termux/files/usr/bin/bash")
                putExtra("com.termux.RUN_COMMAND_ARGUMENTS", arrayOf(scriptPath, bootDirPath))
                putExtra("com.termux.RUN_COMMAND_WORKDIR", "/data/data/com.termux/files/home")
                putExtra("com.termux.RUN_COMMAND_BACKGROUND", false)
                putExtra("com.termux.RUN_COMMAND_SESSION_ACTION", "0")
            }
            startService(intent)
            true
        } catch (e: Exception) {
            tvWizardLog.text = "Не удалось запустить Termux напрямую: ${e.message}"
            false
        }
    }

    private fun downloadAndInstallTermux() {
        pbTermuxDl.visibility = View.VISIBLE
        pbTermuxDl.progress = 0
        btnInstallTermux.isEnabled = false
        tvStep1Status.text = "Скачивание Termux v0.118.3 (ARM64)..."

        lifecycleScope.launch {
            val apkFile = withContext(Dispatchers.IO) {
                try {
                    val out = File(getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: cacheDir, "termux_arm64.apk")
                    var conn = URL(termuxApkUrl).openConnection() as HttpURLConnection
                    conn.instanceFollowRedirects = true
                    conn.connectTimeout = 15000
                    conn.readTimeout = 30000
                    conn.connect()
                    if (conn.responseCode in 300..399) {
                        val loc = conn.getHeaderField("Location")
                        conn.disconnect()
                        conn = URL(loc).openConnection() as HttpURLConnection
                        conn.connect()
                    }
                    val total = conn.contentLength.takeIf { it > 0 } ?: 100 * 1024 * 1024
                    var readSum = 0L
                    conn.inputStream.use { inp ->
                        FileOutputStream(out).use { fos ->
                            val buf = ByteArray(16 * 1024)
                            while (true) {
                                val n = inp.read(buf)
                                if (n <= 0) break
                                fos.write(buf, 0, n)
                                readSum += n
                                val pct = ((readSum * 100) / total).toInt().coerceIn(0, 100)
                                withContext(Dispatchers.Main) { pbTermuxDl.progress = pct }
                            }
                        }
                    }
                    out
                } catch (e: Exception) {
                    withContext(Dispatchers.Main) {
                        tvStep1Status.text = "Ошибка скачивания: ${e.message}"
                    }
                    null
                }
            }
            pbTermuxDl.visibility = View.GONE
            btnInstallTermux.isEnabled = true
            if (apkFile != null && apkFile.exists()) {
                try {
                    val uri = FileProvider.getUriForFile(this@MainActivity, "$packageName.fileprovider", apkFile)
                    val i = Intent(Intent.ACTION_VIEW).apply {
                        setDataAndType(uri, "application/vnd.android.package-archive")
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
                    }
                    startActivity(i)
                    tvStep1Status.text = "Подтвердите установку Termux на экране."
                } catch (e: Exception) {
                    tvStep1Status.text = "Не удалось открыть установщик: ${e.message}"
                }
            }
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        refreshWizardState()
    }

    private fun isServerAlive(): Boolean {
        return try {
            val conn = (URL("$serverUrl/api/info").openConnection() as HttpURLConnection).apply {
                connectTimeout = 900
                readTimeout = 1500
                requestMethod = "GET"
            }
            conn.responseCode == 200
        } catch (_: Exception) {
            false
        }
    }

    private fun tryStartTermuxServer() {
        try {
            val intent = Intent("com.termux.RUN_COMMAND").apply {
                setClassName(termuxPkg, "com.termux.app.RunCommandService")
                putExtra("com.termux.RUN_COMMAND_PATH", "/data/data/com.termux/files/usr/bin/bash")
                putExtra(
                    "com.termux.RUN_COMMAND_ARGUMENTS",
                    arrayOf("-c", "/data/data/com.termux/files/home/.shortcuts/Silero_Reader.sh --no-open >/dev/null 2>&1 &")
                )
                putExtra("com.termux.RUN_COMMAND_WORKDIR", "/data/data/com.termux/files/home")
                putExtra("com.termux.RUN_COMMAND_BACKGROUND", true)
                putExtra("com.termux.RUN_COMMAND_SESSION_ACTION", "0")
            }
            startService(intent)
        } catch (_: Exception) {
        }
    }

    private fun waitForServerAndLoad(autoKickTermux: Boolean = false) {
        lifecycleScope.launch {
            if (withContext(Dispatchers.IO) { isServerAlive() }) {
                tvStatus.text = "Подключено! Открываю читалку..."
                webView.loadUrl(serverUrl)
                return@launch
            }
            if (autoKickTermux) {
                tvStatus.text = "Запуск Silero v5_6_ru в Termux..."
                tryStartTermuxServer()
            }
            for (i in 1..90) {
                delay(1000)
                if (withContext(Dispatchers.IO) { isServerAlive() }) {
                    tvStatus.text = "Готово! Открываю..."
                    webView.loadUrl(serverUrl)
                    return@launch
                }
                tvStatus.text = "Загрузка Silero v5_6_ru ($i с)..."
            }
            splashProgress.visibility = View.GONE
            tvStatus.text = "Не удалось подключиться к 127.0.0.1:8080.\nОткройте «Мастер установки», если это первый запуск."
            btnRetry.visibility = View.VISIBLE
            btnOpenWizard.visibility = View.VISIBLE
        }
    }

    inner class AndroidBridge {
        @JavascriptInterface
        fun updateMediaState(title: String, artist: String, album: String, playing: Boolean) {
            val svc = Intent(this@MainActivity, MediaForegroundService::class.java).apply {
                action = MediaForegroundService.ACTION_UPDATE
                putExtra(MediaForegroundService.EXTRA_TITLE, title)
                putExtra(MediaForegroundService.EXTRA_ARTIST, artist)
                putExtra(MediaForegroundService.EXTRA_ALBUM, album)
                putExtra(MediaForegroundService.EXTRA_PLAYING, playing)
            }
            try {
                ContextCompat.startForegroundService(this@MainActivity, svc)
            } catch (_: Exception) {
            }
        }
    }

    private fun shutdownTermuxServer() {
        Thread {
            try {
                val conn = (URL("$serverUrl/api/shutdown").openConnection() as HttpURLConnection).apply {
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
                "pkill -9 -f proot 2>/dev/null || true"
            val intent = Intent("com.termux.RUN_COMMAND").apply {
                setClassName(termuxPkg, "com.termux.app.RunCommandService")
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

    override fun onDestroy() {
        try {
            unregisterReceiver(mediaCmdReceiver)
        } catch (_: Exception) {
        }
        if (isFinishing) {
            try {
                stopService(Intent(this, MediaForegroundService::class.java))
            } catch (_: Exception) {
            }
            shutdownTermuxServer()
        }
        webView.destroy()
        super.onDestroy()
    }
}
