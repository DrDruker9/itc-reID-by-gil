// MTMC Dashboard - SSE client + video upload

let eventSource = null;
let matchCount = 0;

// DOM elements
const cam1Img = document.getElementById("cam1-img");
const cam2Img = document.getElementById("cam2-img");
const cam1Stats = document.getElementById("cam1-stats");
const cam2Stats = document.getElementById("cam2-stats");
const cam1Name = document.getElementById("cam1-name");
const cam2Name = document.getElementById("cam2-name");
const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const matchBody = document.getElementById("match-body");
const matchCountEl = document.getElementById("match-count");
const statsBar = document.getElementById("stats-bar");

// Upload elements
const fileCam1 = document.getElementById("file-cam1");
const fileCam2 = document.getElementById("file-cam2");
const labelCam1 = document.getElementById("label-cam1");
const labelCam2 = document.getElementById("label-cam2");
const uploadBox1 = document.getElementById("upload-box-1");
const uploadBox2 = document.getElementById("upload-box-2");
const btnUpload = document.getElementById("btn-upload");
const uploadStatus = document.getElementById("upload-status");

// ── Upload logic ─────────────────────────────────────────────────

function updateUploadBtn() {
    btnUpload.disabled = !(fileCam1.files.length && fileCam2.files.length);
}

fileCam1.addEventListener("change", function() {
    if (fileCam1.files.length) {
        labelCam1.textContent = fileCam1.files[0].name;
        uploadBox1.classList.add("selected");
    }
    updateUploadBtn();
});

fileCam2.addEventListener("change", function() {
    if (fileCam2.files.length) {
        labelCam2.textContent = fileCam2.files[0].name;
        uploadBox2.classList.add("selected");
    }
    updateUploadBtn();
});

btnUpload.addEventListener("click", function() {
    if (!fileCam1.files.length || !fileCam2.files.length) return;

    const formData = new FormData();
    formData.append("cam1", fileCam1.files[0]);
    formData.append("cam2", fileCam2.files[0]);

    btnUpload.disabled = true;
    btnUpload.textContent = "Uploading...";
    uploadStatus.textContent = "Uploading...";

    fetch("/api/upload", { method: "POST", body: formData })
    .then(function(r) { return r.json(); })
    .then(function(data) {
        if (data.status === "uploaded") {
            uploadStatus.textContent = "Ready — both videos uploaded";
            uploadStatus.style.color = "#34d399";
            btnUpload.textContent = "Uploaded";
            if (data.files.cam1) cam1Name.textContent = data.files.cam1;
            if (data.files.cam2) cam2Name.textContent = data.files.cam2;
        } else {
            uploadStatus.textContent = "Upload failed: " + (data.error || "unknown");
            uploadStatus.style.color = "#f87171";
            btnUpload.textContent = "Upload";
            btnUpload.disabled = false;
        }
    })
    .catch(function(err) {
        uploadStatus.textContent = "Upload error: " + err.message;
        uploadStatus.style.color = "#f87171";
        btnUpload.textContent = "Upload";
        btnUpload.disabled = false;
    });
});

// ── Status & rendering ───────────────────────────────────────────

function setStatus(running) {
    statusDot.className = "status-dot " + (running ? "running" : "stopped");
    statusText.textContent = running ? "Running" : "Stopped";
}

function confClass(conf) {
    if (conf >= 0.7) return "conf-high";
    if (conf >= 0.5) return "conf-med";
    return "conf-low";
}

function cropImg(b64) {
    if (!b64) return '<span class="no-crop">-</span>';
    return '<img class="crop-thumb" src="data:image/jpeg;base64,' + b64 + '" alt="crop">';
}

function addMatch(data) {
    matchCount++;
    matchCountEl.textContent = matchCount;

    const row = document.createElement("tr");
    row.innerHTML =
        '<td>#' + matchCount + '</td>' +
        '<td class="crop-cell">' + cropImg(data.cam1_crop_b64) + '</td>' +
        '<td class="crop-cell">' + cropImg(data.cam2_crop_b64) + '</td>' +
        '<td>Track ' + data.cam1_track_id + '</td>' +
        '<td>Track ' + data.cam2_track_id + '</td>' +
        '<td><span class="conf-badge ' + confClass(data.confidence) + '">' +
            (data.confidence * 100).toFixed(1) + '%</span></td>' +
        '<td>' + (data.appearance_score * 100).toFixed(1) + '%</td>' +
        '<td>' + (data.temporal_score * 100).toFixed(1) + '%</td>' +
        '<td>' + data.travel_time.toFixed(1) + 's</td>';

    // Insert at top
    if (matchBody.firstChild) {
        matchBody.insertBefore(row, matchBody.firstChild);
    } else {
        matchBody.appendChild(row);
    }
}

function startSSE() {
    if (eventSource) eventSource.close();

    eventSource = new EventSource("/api/stream");

    eventSource.onmessage = function(e) {
        const data = JSON.parse(e.data);

        if (data.type === "frame") {
            if (data.cam1_img) {
                cam1Img.src = "data:image/jpeg;base64," + data.cam1_img;
            }
            if (data.cam2_img) {
                cam2Img.src = "data:image/jpeg;base64," + data.cam2_img;
            }
            cam1Stats.textContent = "Frame " + data.cam1_frame_idx + " | " + data.cam1_tracks + " tracks";
            cam2Stats.textContent = "Frame " + data.cam2_frame_idx + " | " + data.cam2_tracks + " tracks";
            statsBar.innerHTML =
                'Gallery: <span>' + data.gallery_size + '</span> &nbsp;|&nbsp; ' +
                'Matches: <span>' + data.total_matches + '</span>';
        } else if (data.type === "match") {
            addMatch(data);
        } else if (data.type === "done") {
            setStatus(false);
            statsBar.innerHTML += ' &nbsp;|&nbsp; <span style="color:#34d399">Processing complete</span>';
        }
    };

    eventSource.onerror = function() {
        // Will auto-reconnect
    };
}

// Start pipeline
document.getElementById("btn-start").addEventListener("click", function() {
    // Reset match table
    matchCount = 0;
    matchCountEl.textContent = "0";
    matchBody.innerHTML = "";

    const payload = {
        expected_seconds: parseFloat(document.getElementById("travel-time").value),
        tolerance_seconds: parseFloat(document.getElementById("tolerance").value),
        confidence_threshold: parseFloat(document.getElementById("conf-thresh").value),
    };

    fetch("/api/start", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
    })
    .then(function(r) { return r.json(); })
    .then(function(data) {
        if (data.status === "started" || data.status === "already_running") {
            setStatus(true);
            startSSE();
        } else if (data.message) {
            alert(data.message);
        }
    });
});

// Stop pipeline
document.getElementById("btn-stop").addEventListener("click", function() {
    fetch("/api/stop", { method: "POST" })
    .then(function(r) { return r.json(); })
    .then(function() { setStatus(false); });
    if (eventSource) eventSource.close();
});
