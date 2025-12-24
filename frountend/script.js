function switchModel() {
    ["heart","ecg","pneumonia"].forEach(id =>
        document.getElementById(id).classList.add("hidden")
    );
    document.getElementById(modelSelect.value).classList.remove("hidden");
}

function showResult(title, text, confidence) {
    resultBox.classList.remove("hidden");
    resultTitle.innerText = title;
    resultText.innerText = text;
    barFill.style.width = Math.round(confidence * 100) + "%";
    confidenceText.innerText = "Confidence: " + Math.round(confidence * 100) + "%";
}

/* HEART */
function predictHeart() {
    fetch("http://127.0.0.1:5000/", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify({
            age:+age.value, sex:+sex.value, cp:+cp.value,
            trestbps:+trestbps.value, chol:+chol.value,
            fbs:+fbs.value, restecg:+restecg.value,
            thalach:+thalach.value, exang:+exang.value,
            oldpeak:+oldpeak.value, slope:+slope.value,
            ca:+ca.value, thal:+thal.value
        })
    })
    .then(r=>r.json())
    .then(d=>{
        const msg = d.prediction===1
            ? "High Risk of Heart Disease"
            : "Low Risk / Healthy";
        showResult("Heart Disease Result", msg, 0.85);
    });
}

/* ECG */
function predictECG() {
    const fd = new FormData();
    fd.append("file", ecgFile.files[0]);

    fetch("http://127.0.0.1:5000/predict_ecg/", {method:"POST", body:fd})
    .then(r=>r.json())
    .then(d=>showResult("ECG Analysis", d.prediction, d.confidence));
}

/* PNEUMONIA */
function predictPneumonia() {
    const fd = new FormData();
    fd.append("file", pneumoniaFile.files[0]);

    fetch("http://127.0.0.1:5000/predict_pneumonia/", {method:"POST", body:fd})
    .then(r=>r.json())
    .then(d=>showResult("Pneumonia Detection", d.prediction, d.confidence));
}
