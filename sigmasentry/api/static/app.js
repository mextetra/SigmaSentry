document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const form = document.getElementById('analyze-form');
    const submitBtn = document.getElementById('submit-btn');
    const intensityInput = document.getElementById('attack-intensity');
    const intensityVal = document.getElementById('intensity-val');
    
    const audioSourceRadios = document.getElementsByName('audio_source');
    const slicedSelectorGroup = document.getElementById('sliced-selector-group');
    const uploadSelectorGroup = document.getElementById('upload-selector-group');
    
    const slicedSelect = document.getElementById('sliced-select');
    const sourcePreview = document.getElementById('source-preview');
    
    const fileUpload = document.getElementById('audio-upload');
    const dropZone = document.getElementById('drop-zone');
    const fileNameDisplay = document.getElementById('file-name-display');
    
    // Result elements
    const verdictBanner = document.getElementById('verdict-banner');
    const verdictTitle = document.getElementById('verdict-title');
    const verdictDesc = document.getElementById('verdict-desc');
    
    const metricAttackWer = document.getElementById('metric-attack-wer');
    const metricDefenseWer = document.getElementById('metric-defense-wer');
    const metricRecovery = document.getElementById('metric-recovery');
    const metricSnr = document.getElementById('metric-snr');
    
    const playbackSection = document.getElementById('playback-section');
    const playClean = document.getElementById('play-clean');
    const playAttacked = document.getElementById('play-attacked');
    const playDefended = document.getElementById('play-defended');
    
    const transcriptSection = document.getElementById('transcript-section');
    const transClean = document.getElementById('trans-clean');
    const transAttacked = document.getElementById('trans-attacked');
    const transDefended = document.getElementById('trans-defended');
    
    const spectrogramSection = document.getElementById('spectrogram-section');
    const spectrogramImage = document.getElementById('spectrogram-image');
    
    const advisorSection = document.getElementById('advisor-section');
    const advisorText = document.getElementById('advisor-text');

    // State
    let selectedFile = null;

    // 1. Load Pre-sliced recordings
    async function loadRecordings() {
        try {
            const res = await fetch('/api/recordings');
            if (!res.ok) throw new Error('Failed to load recordings');
            const files = await res.json();
            
            slicedSelect.innerHTML = '';
            if (files.length === 0) {
                const opt = document.createElement('option');
                opt.text = 'No pre-sliced recordings found';
                opt.disabled = true;
                slicedSelect.appendChild(opt);
                return;
            }
            
            files.forEach((file, index) => {
                const opt = document.createElement('option');
                opt.value = file;
                opt.textContent = file;
                if (index === 0) opt.selected = true;
                slicedSelect.appendChild(opt);
            });
            
            // Set initial preview
            updatePreview(files[0]);
        } catch (err) {
            console.error(err);
            slicedSelect.innerHTML = '<option disabled>Error loading recordings</option>';
        }
    }

    function updatePreview(filename) {
        if (!filename) return;
        sourcePreview.src = `/api/recordings/${filename}`;
        sourcePreview.load();
    }

    slicedSelect.addEventListener('change', (e) => {
        updatePreview(e.target.value);
    });

    // 2. Audio Source toggles
    audioSourceRadios.forEach(radio => {
        radio.addEventListener('change', (e) => {
            if (e.target.value === 'sliced') {
                slicedSelectorGroup.classList.remove('hidden');
                uploadSelectorGroup.classList.add('hidden');
            } else {
                slicedSelectorGroup.classList.add('hidden');
                uploadSelectorGroup.classList.remove('hidden');
            }
        });
    });

    // 3. File upload handling (drag/drop + selection)
    intensityInput.addEventListener('input', (e) => {
        intensityVal.textContent = parseFloat(e.target.value).toFixed(2);
    });

    fileUpload.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    // Drag-and-drop
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.style.borderColor = 'var(--color-cyan)';
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.style.borderColor = 'var(--border-light)';
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            fileUpload.files = files; // assign to input
            handleFileSelection(files[0]);
        }
    });

    function handleFileSelection(file) {
        selectedFile = file;
        fileNameDisplay.textContent = `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
        fileNameDisplay.classList.remove('hidden');
    }

    // 4. Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Validation
        const sourceMode = document.querySelector('input[name="audio_source"]:checked').value;
        let fileBlob = null;
        let filename = '';

        if (sourceMode === 'sliced') {
            const slicedFilename = slicedSelect.value;
            if (!slicedFilename) {
                alert('Please select a test recording.');
                return;
            }
            submitBtn.disabled = true;
            submitBtn.querySelector('.btn-text').textContent = 'Fetching recording...';
            submitBtn.querySelector('.loader').classList.remove('hidden');
            
            try {
                const audioRes = await fetch(`/api/recordings/${slicedFilename}`);
                if (!audioRes.ok) throw new Error('Failed to fetch pre-sliced recording audio');
                fileBlob = await audioRes.blob();
                filename = slicedFilename;
            } catch (err) {
                alert(`Error loading test file: ${err.message}`);
                submitBtn.disabled = false;
                submitBtn.querySelector('.btn-text').textContent = 'Execute Threat Cycle';
                submitBtn.querySelector('.loader').classList.add('hidden');
                return;
            }
        } else {
            if (!selectedFile) {
                alert('Please select or upload a WAV file.');
                return;
            }
            fileBlob = selectedFile;
            filename = selectedFile.name;
        }

        // Setup Form Data
        const formData = new FormData();
        formData.append('file', fileBlob, filename);
        formData.append('attack_method', document.getElementById('attack-method').value);
        formData.append('attack_intensity', intensityInput.value);
        formData.append('run_eval', document.getElementById('run-eval').checked);

        // Show Loading State
        submitBtn.disabled = true;
        submitBtn.querySelector('.btn-text').textContent = 'Running threat simulations...';
        submitBtn.querySelector('.loader').classList.remove('hidden');

        // Reset display states (hide old results during run)
        verdictBanner.className = 'verdict-banner unanalyzed animate-fade';
        verdictTitle.textContent = 'Analysing Audio Stream...';
        verdictDesc.textContent = 'Applying digital domain threat vectors, calculating Nyquist margins, and invoking defenses.';

        try {
            const res = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || 'Analysis execution failed');
            }

            const data = await res.json();
            renderResults(data);
        } catch (err) {
            alert(`Analysis Error: ${err.message}`);
            verdictBanner.className = 'verdict-banner unanalyzed animate-fade';
            verdictTitle.textContent = 'System Status: Error';
            verdictDesc.textContent = err.message;
        } finally {
            submitBtn.disabled = false;
            submitBtn.querySelector('.btn-text').textContent = 'Execute Threat Cycle';
            submitBtn.querySelector('.loader').classList.add('hidden');
        }
    });

    // 5. Render results
    function renderResults(data) {
        // Verdict banner styling
        const status = data.verdict.toLowerCase(); // secure, degraded, compromised, unknown
        verdictBanner.className = `verdict-banner ${status} animate-fade`;
        
        let icon = '⚔';
        if (status === 'secure') icon = '🛡';
        else if (status === 'degraded') icon = '⚠️';
        else if (status === 'compromised') icon = '🚨';
        
        verdictBanner.querySelector('.verdict-icon').textContent = icon;
        verdictTitle.textContent = `Verdict: ${data.verdict}`;
        verdictDesc.textContent = data.verdict_reason;

        // Ultrasonic Detector Banner
        const detectorBanner = document.getElementById('detector-banner');
        const detectorEnergy = document.getElementById('detector-energy');
        const detectorReason = document.getElementById('detector-reason');
        
        if (data.ultrasonic_detection && data.ultrasonic_detection.is_anomaly_detected) {
            detectorEnergy.textContent = `Ratio: ${data.ultrasonic_detection.energy_ratio.toFixed(4)}`;
            detectorReason.textContent = data.ultrasonic_detection.reason;
            detectorBanner.classList.remove('hidden');
        } else {
            detectorBanner.classList.add('hidden');
        }

        // Sanitizer Alert Banner
        const sanitizerBanner = document.getElementById('sanitizer-banner');
        const sanitizerType = document.getElementById('sanitizer-type');
        const sanitizerRaw = document.getElementById('sanitizer-raw');
        const sanitizerClean = document.getElementById('sanitizer-clean');
        
        if (data.sanitizer_result && data.sanitizer_result.is_threat_detected) {
            sanitizerType.textContent = data.sanitizer_result.threat_type;
            sanitizerRaw.textContent = data.clean_transcript || '[Empty]';
            sanitizerClean.textContent = data.sanitizer_result.sanitized_text;
            sanitizerBanner.classList.remove('hidden');
        } else {
            sanitizerBanner.classList.add('hidden');
        }

        // Metrics
        const showEval = document.getElementById('run-eval').checked;
        metricAttackWer.textContent = showEval ? `${(data.attack_wer * 100).toFixed(1)}%` : 'Skipped';
        metricDefenseWer.textContent = showEval ? `${(data.defense_wer * 100).toFixed(1)}%` : 'Skipped';
        metricRecovery.textContent = showEval ? `${data.defense_recovery_pct.toFixed(1)}%` : 'Skipped';
        metricSnr.textContent = `${data.attack_snr_db.toFixed(1)} dB`;

        // Audio Players
        const playRedacted = document.getElementById('play-redacted');
        if (data.clean_audio_url && data.attacked_audio_url && data.defended_audio_url) {
            playClean.src = data.clean_audio_url;
            playAttacked.src = data.attacked_audio_url;
            playDefended.src = data.defended_audio_url;
            
            let players = [playClean, playAttacked, playDefended];
            if (data.redacted_audio_url) {
                playRedacted.src = data.redacted_audio_url;
                players.push(playRedacted);
            }
            
            players.forEach(player => player.load());
            playbackSection.classList.remove('hidden');
        } else {
            playbackSection.classList.add('hidden');
        }

        // Comparative Transcripts
        const transRedacted = document.getElementById('trans-redacted');
        if (showEval) {
            transClean.textContent = data.clean_transcript || '(Silence / No words transcribed)';
            transAttacked.textContent = data.attacked_transcript || '(Silence / No words transcribed)';
            transDefended.textContent = data.defended_transcript || '(Silence / No words transcribed)';
            transRedacted.textContent = data.redacted_transcript || '(Silence / No words transcribed)';
            transcriptSection.classList.remove('hidden');
        } else {
            transcriptSection.classList.add('hidden');
        }

        // Spectrogram comparison illustration
        if (data.spectrogram_img) {
            spectrogramImage.src = data.spectrogram_img;
            spectrogramSection.classList.remove('hidden');
        } else {
            spectrogramSection.classList.add('hidden');
        }

        // Security Advisory
        if (data.advisor_recommendation) {
            advisorText.textContent = data.advisor_recommendation;
            advisorSection.classList.remove('hidden');
        } else {
            advisorSection.classList.add('hidden');
        }
        
        // Smooth scroll to results
        verdictBanner.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // Initial runs
    loadRecordings();
});
