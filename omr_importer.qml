// ============================================================================
// omr_importer.qml — MuseScore 4 Plugin: Local OMR Importer (PDF/Image -> MusicXML)
// Compatible with MuseScore 4.x (Qt 6) on macOS, Windows, and Linux
// ============================================================================

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as QtDialogs
import MuseScore 3.0
import FileIO 3.0

MuseScore {
    id: pluginRoot

    title: "OMR Importer (PDF / Image)"
    description: "Converts PDF or image sheet music into MusicXML locally via homr and opens it in MuseScore 4."
    version: "1.0.0"
    categoryCode: "import"
    pluginType: "dialog"
    requiresScore: false

    width: 600
    height: 525

    property string pluginDir: ""
    property string inputFilePath: ""
    property string outputDirPath: ""
    property string statusFilePath: ""
    property string lastCommand: ""
    property bool isRunning: false
    property int elapsedSeconds: 0

    function urlToLocalPath(urlStr) {
        if (!urlStr) return ""
        var s = urlStr.toString()
        if (s.indexOf("file://") === 0) {
            s = s.substring(7)
        }
        try {
            s = decodeURIComponent(s)
        } catch (e) {
            // Keep raw string if URI decoding fails
        }
        // On Windows, Qt file:///C:/... leaves a leading slash before drive letter
        if (Qt.platform.os === "windows" && /^\/[A-Za-z]:\//.test(s)) {
            s = s.substring(1)
        }
        if (s.length > 1 && s.charAt(s.length - 1) === "/") {
            s = s.substring(0, s.length - 1)
        }
        return s
    }

    function getInstallerHint() {
        if (Qt.platform.os === "windows") return "install_windows.bat"
        if (Qt.platform.os === "osx") return "install_mac.command"
        return "./install_linux.sh"
    }

    function getPythonBinPath() {
        if (Qt.platform.os === "windows") {
            return pluginDir + "/.venv/Scripts/python.exe"
        }
        return pluginDir + "/.venv/bin/python"
    }

    function getLauncherPath() {
        if (Qt.platform.os === "windows") {
            return pluginDir + "/run_worker.bat"
        }
        return pluginDir + "/run_worker.sh"
    }

    function ensurePluginDir() {
        if (!pluginDir) {
            pluginDir = urlToLocalPath(Qt.resolvedUrl("."))
        }
        return pluginDir
    }

    function dirName(filePath) {
        if (!filePath) return ""
        var idx = filePath.lastIndexOf("/")
        return idx > 0 ? filePath.substring(0, idx) : ""
    }

    function hasUnsafeChars(p) {
        return /["\r\n\0]/.test(p)
    }

    function setStatus(msg, colorHex) {
        statusLabel.text = msg
        statusLabel.color = colorHex
    }

    function startConversion() {
        ensurePluginDir()
        var inputPath = inputField.text.trim()
        var outDir = outputField.text.trim()
        var engine = engineCombo.currentText

        if (!inputPath) {
            setStatus("Select a PDF, PNG, or JPG file first.", "#c0392b")
            return
        }
        if (!outDir) {
            outDir = dirName(inputPath) + "/omr_musicxml"
            outputField.text = outDir
        }

        var pythonBin = getPythonBinPath()
        var workerScript = pluginDir + "/omr_worker.py"
        var launcherPath = getLauncherPath()
        // Use pluginDir (canonical path inside MuseScore Plugins, avoids macOS /var -> /private/var symlink block)
        var jobFilePath = pluginDir + "/musescore_omr_job.json"
        statusFilePath = pluginDir + "/musescore_omr_status.json"

        jobFileIO.source = jobFilePath
        var jobWritten = jobFileIO.write(JSON.stringify({
            input_file: inputPath,
            output_dir: outDir,
            engine: engine,
            status_file: statusFilePath,
            ocr_text: checkOcrText.checked,
            scan_annotations: checkScanAnnotations.checked,
            refine_lyrics: checkRefineLyrics.checked,
            strip_articulations: checkStripArticulations.checked,
            mark_uncertain: checkMarkUncertain.checked,
            export_pdf: checkExportVerify.checked,
            verify_concordance: checkExportVerify.checked
        }))
        if (!jobWritten) {
            setStatus("Could not write job file: " + jobFilePath, "#c0392b")
            return
        }

        statusFileIO.source = statusFilePath
        statusFileIO.write(JSON.stringify({
            status: "starting",
            stage: "launching",
            message: "Launching local OMR worker..."
        }))

        lastCommand = "\"" + pythonBin + "\" \"" + workerScript + "\" \"" +
                      inputPath + "\" \"" + outDir + "\" --engine " + engine +
                      " --status-file \"" + statusFilePath + "\"" +
                      (checkOcrText.checked ? "" : " --no-ocr-text") +
                      (checkScanAnnotations.checked ? " --scan-annotations" : "") +
                      (checkMarkUncertain.checked ? " --mark-uncertain" : "") +
                      (checkExportVerify.checked ? " --export-pdf --verify-concordance" : "")

        isRunning = true
        elapsedSeconds = 0
        fallbackField.text = ""
        fallbackRow.visible = false
        setStatus("Launching " + engine + " worker (non-blocking)...", "#1d4ed8")

        // MuseScore 4 MsProcess::start(program) takes a single executable path with zero args
        omrProcess.start(launcherPath)
        pollTimer.start()
    }

    function handleStatusPoll() {
        if (!isRunning) {
            pollTimer.stop()
            return
        }
        elapsedSeconds += 1
        statusFileIO.source = statusFilePath
        var raw = statusFileIO.read()
        if (!raw || raw.trim().length === 0) {
            checkStartupTimeout()
            return
        }

        var data = null
        try {
            data = JSON.parse(raw)
        } catch (e) {
            return
        }

        if (!data || !data.status) {
            return
        }

        if (data.status === "starting") {
            checkStartupTimeout()
            return
        }

        if (data.status === "running") {
            var stageMsg = data.message || "Running OMR..."
            setStatus(stageMsg + " (" + Math.floor(elapsedSeconds / 2) + "s)", "#1d4ed8")
            return
        }

        if (data.status === "done") {
            pollTimer.stop()
            isRunning = false
            var xmlPath = data.output_musicxml || ""
            if (!xmlPath) {
                setStatus("Worker finished without returning a MusicXML path.", "#c0392b")
                return
            }
            setStatus("Opening MusicXML in MuseScore: " + xmlPath, "#15803d")
            var score = readScore(xmlPath)
            var extraInfo = data.concordance_summary ? ("\n" + data.concordance_summary) : ""
            if (score) {
                setStatus("Imported successfully: " + xmlPath + extraInfo, "#15803d")
            } else {
                setStatus("MusicXML saved at " + xmlPath + extraInfo, "#b45309")
            }
            return
        }

        if (data.status === "error") {
            pollTimer.stop()
            isRunning = false
            setStatus("OMR error: " + (data.message || "Unknown error"), "#c0392b")
            fallbackField.text = lastCommand
            fallbackRow.visible = true
        }
    }

    function checkStartupTimeout() {
        // 500ms interval -> 30 ticks = 15 seconds
        if (elapsedSeconds >= 30) {
            pollTimer.stop()
            isRunning = false
            setStatus(
                "Worker did not start after 15s. Run " + getInstallerHint() + " first, or run manually:",
                "#c0392b"
            )
            fallbackField.text = lastCommand
            fallbackRow.visible = true
        }
    }

    Component.onCompleted: {
        ensurePluginDir()
    }

    onRun: {
        ensurePluginDir()
        setStatus("Ready. Select a PDF or image score to import.", "#374151")
    }

    QProcess {
        id: omrProcess
    }

    FileIO {
        id: jobFileIO
        onError: function(msg) {
            setStatus("FileIO job write error: " + msg, "#c0392b")
        }
    }

    FileIO {
        id: statusFileIO
        onError: function(msg) {
            // Ignore transient read errors while worker writes status
        }
    }

    Timer {
        id: pollTimer
        interval: 500
        repeat: true
        running: false
        onTriggered: handleStatusPoll()
    }

    QtDialogs.FileDialog {
        id: openFileDialog
        title: "Select Sheet Music (PDF, PNG, JPG)"
        fileMode: QtDialogs.FileDialog.OpenFile
        nameFilters: [
            "Sheet Music (*.pdf *.png *.jpg *.jpeg)",
            "PDF Files (*.pdf)",
            "Images (*.png *.jpg *.jpeg)",
            "All Files (*)"
        ]
        onAccepted: {
            var p = urlToLocalPath(openFileDialog.selectedFile)
            if (p) {
                inputFilePath = p
                inputField.text = p
                outputDirPath = dirName(p) + "/omr_musicxml"
                outputField.text = outputDirPath
                setStatus("File selected. Click Import & Convert.", "#374151")
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12

        Label {
            text: "OMR Importer v1.3 — PDF / Image to MusicXML (Local)"
            font.bold: true
            font.pixelSize: 16
        }

        GridLayout {
            Layout.fillWidth: true
            columns: 3
            columnSpacing: 8
            rowSpacing: 8

            Label { text: "Score file:" }
            TextField {
                id: inputField
                Layout.fillWidth: true
                placeholderText: "Choose a .pdf, .png, or .jpg sheet music file..."
                enabled: !isRunning
            }
            Button {
                text: "Browse..."
                enabled: !isRunning
                onClicked: openFileDialog.open()
            }

            Label { text: "Output folder:" }
            TextField {
                id: outputField
                Layout.fillWidth: true
                Layout.columnSpan: 2
                placeholderText: "Auto: <input_folder>/omr_musicxml"
                enabled: !isRunning
            }

            Label { text: "OMR engine:" }
            ComboBox {
                id: engineCombo
                Layout.columnSpan: 2
                Layout.preferredWidth: 180
                model: ["homr", "oemer", "audiveris", "not_angka"]
                enabled: !isRunning
            }
        }

        CheckBox {
            id: checkOcrText
            text: "Extract lyrics, chords & annotations (PDF text / RapidOCR)"
            checked: true
            enabled: !isRunning
        }

        CheckBox {
            id: checkScanAnnotations
            text: "Also scan image for handwritten annotations on PDFs"
            checked: false
            enabled: !isRunning && checkOcrText.checked
        }

        CheckBox {
            id: checkRefineLyrics
            text: "Refine lyrics & restore hyphens from PDF text layer"
            checked: true
            enabled: !isRunning
        }

        CheckBox {
            id: checkStripArticulations
            text: "Strip stray articulations / ornaments (vocal score cleanup)"
            checked: false
            enabled: !isRunning
        }

        CheckBox {
            id: checkMarkUncertain
            text: "Mark uncertain measures (@check in red)"
            checked: false
            enabled: !isRunning
        }

        CheckBox {
            id: checkExportVerify
            text: "Export final PDF & verify concordance vs original"
            checked: false
            enabled: !isRunning
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 10

            BusyIndicator {
                running: isRunning
                visible: isRunning
                implicitWidth: 24
                implicitHeight: 24
            }

            Label {
                id: statusLabel
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: "Ready."
                color: "#374151"
            }
        }

        ColumnLayout {
            id: fallbackRow
            Layout.fillWidth: true
            visible: false
            spacing: 4

            Label {
                text: "CLI command (for Terminal debugging):"
                font.pixelSize: 11
                color: "#6b7280"
            }
            TextField {
                id: fallbackField
                Layout.fillWidth: true
                readOnly: true
                selectByMouse: true
                font.family: "Menlo"
                font.pixelSize: 11
            }
        }

        Item { Layout.fillHeight: true }

        RowLayout {
            Layout.fillWidth: true
            Item { Layout.fillWidth: true }

            Button {
                text: "Close"
                onClicked: {
                    pollTimer.stop()
                    isRunning = false
                    Qt.quit()
                }
            }

            Button {
                text: isRunning ? "Converting..." : "Import & Convert"
                highlighted: true
                enabled: !isRunning
                onClicked: startConversion()
            }
        }
    }
}
