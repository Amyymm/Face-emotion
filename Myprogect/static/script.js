
import {
    FaceLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.getElementById("camera");
const canvas = document.getElementById("overlay");
const context = canvas.getContext("2d");

const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const cameraMessage = document.getElementById("camera-message");

let cameraStream = null;
let faceLandmarker = null;
let animationId = null;
let isRunning = false;

let previousJaw = 0;
let smoothSmile = 0;
let smoothSad = 0;
let smoothJaw = 0;

const lipPoints = new Set([
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291,
    409, 185, 40, 39, 37, 0,
    267, 269, 270, 415,
    78, 95, 88, 178, 87, 14,
    317, 402, 318, 324, 308,
    191, 80, 81, 82, 13, 312,
    311, 310
]);

async function initializeFaceLandmarker() {

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath:
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            numFaces: 1,
            outputFaceBlendshapes: true
        }
    );
}


function getScore(categories, name) {

    const item = categories.find(
        element => element.categoryName === name
    );

    return item ? item.score : 0;
}



function analyzeEmotion(categories) {

    const smile =
        (getScore(categories, "mouthSmileLeft") +
         getScore(categories, "mouthSmileRight")) / 2;

    const frown =
        (getScore(categories, "mouthFrownLeft") +
         getScore(categories, "mouthFrownRight")) / 2;

    const innerBrow = getScore(
        categories,
        "browInnerUp"
    );

    const eyeSquint =
        (getScore(categories, "eyeSquintLeft") +
         getScore(categories, "eyeSquintRight")) / 2;

    const sadScore = frown * 0.65 + innerBrow * 0.35;

    smoothSmile = smoothSmile * 0.7 + smile * 0.3;
    smoothSad = smoothSad * 0.7 + sadScore * 0.3;

    if (smoothSmile > 0.40) {
        return "Радість";
    }

    if (smoothSad > 0.28 && smoothSmile < 0.25) {
        return "Сум";
    }

    return "Нейтральність";
}



function analyzeSpeech(categories) {

    const jaw = getScore(categories, "jawOpen");

    smoothJaw = smoothJaw * 0.6 + jaw * 0.4;

    const movement = Math.abs(jaw - previousJaw);

    previousJaw = jaw;

    if (smoothJaw > 0.38 || (smoothJaw > 0.18 && movement > 0.025)) {
        return "Можливе мовлення";
    }

    return "Не говорить";
}



async function startCamera() {

    if (isRunning) return;

    try {

        cameraMessage.style.display = "block";
        cameraMessage.textContent = "Завантаження AI...";

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 1280 },
                height: { ideal: 720 },
                facingMode: "user"
            },
            audio: false
        });

        video.srcObject = cameraStream;

        await video.play();

        await initializeFaceLandmarker();

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        isRunning = true;

        cameraMessage.style.display = "none";

        detectFace();

    } catch (error) {

        console.error("Помилка:", error);

        stopCamera();

        cameraMessage.style.display = "block";
        cameraMessage.textContent = "Помилка запуску AI або камери";
    }
}



function detectFace() {

    if (!isRunning || !faceLandmarker) return;

    if (video.readyState >= 2) {

        const results = faceLandmarker.detectForVideo(
            video,
            performance.now()
        );

        context.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
        );

        if (results.faceLandmarks.length > 0) {

            const landmarks = results.faceLandmarks[0];

            const categories =
                results.faceBlendshapes[0].categories;

            // ВИЗНАЧАЄМО ЕМОЦІЮ

            const emotion = analyzeEmotion(categories);

            document.getElementById("emotion").textContent =
                emotion;

            // ВИЗНАЧАЄМО МОВЛЕННЯ

            const speech = analyzeSpeech(categories);

            document.getElementById("speech").textContent =
                speech;

            document.getElementById("face").textContent =
                "Обличчя знайдено";

            // МАЛЮЄМО ТОЧКИ

            landmarks.forEach((point, index) => {

                const x = point.x * canvas.width;
                const y = point.y * canvas.height;

                context.beginPath();

                if (lipPoints.has(index)) {

                    context.fillStyle = "#ff4fa3";
                    context.arc(x, y, 3, 0, Math.PI * 2);

                } else {

                    context.fillStyle = "#35dcff";
                    context.arc(x, y, 1.5, 0, Math.PI * 2);

                }

                context.fill();
            });

        } else {

            document.getElementById("face").textContent =
                "Обличчя не знайдено";

            document.getElementById("emotion").textContent =
                "Очікування...";

            document.getElementById("speech").textContent =
                "Не визначено";

            previousJaw = 0;
        }
    }

    animationId = requestAnimationFrame(detectFace);
}


function stopCamera() {

    isRunning = false;

    if (animationId !== null) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

        cameraStream = null;
    }

    video.srcObject = null;

    context.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    if (faceLandmarker) {
        faceLandmarker.close();
        faceLandmarker = null;
    }

    previousJaw = 0;
    smoothSmile = 0;
    smoothSad = 0;
    smoothJaw = 0;

    cameraMessage.style.display = "block";
    cameraMessage.textContent = "Камера зупинена";

    document.getElementById("face").textContent =
        "Не знайдено";

    document.getElementById("emotion").textContent =
        "Очікування...";

    document.getElementById("speech").textContent =
        "Не визначено";
}



startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);
