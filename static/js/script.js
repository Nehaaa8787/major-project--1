// ==========================================
// COTTONSENSE - MAIN JAVASCRIPT
// AI DETECTION + LOCATION + CHATBOT + FEEDBACK
// ==========================================


// ==========================================
// NAVIGATION
// ==========================================

function toggleMenu() {

    document.getElementById("navigation")
        ?.classList.toggle("open");

}


// ==========================================
// HELPER FUNCTIONS
// ==========================================

function getElement(id) {

    return document.getElementById(id);

}

function setHidden(id, hidden) {

    const element = getElement(id);

    if (element) {

        element.classList.toggle("hidden", hidden);

    }

}


// ==========================================
// IMAGE UPLOAD
// ==========================================

const imageInput = getElement("imageInput");

const uploadArea = getElement("uploadArea");

const previewContainer = getElement("previewContainer");

const imagePreview = getElement("imagePreview");

const removeImage = getElement("removeImage");

const uploadForm = getElement("uploadForm");

let selectedFile = null;


function displayImage(file) {

    if (!file) return;

    const allowed = ["image/jpeg", "image/png"];

    if (!allowed.includes(file.type)) {

        alert("Please select a JPG, JPEG or PNG image.");

        return;

    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = function(event) {

        imagePreview.src = event.target.result;

        setHidden("previewContainer", false);

    };

    reader.readAsDataURL(file);

    setHidden("resultSection", true);

}


imageInput?.addEventListener("change", function() {

    displayImage(this.files[0]);

});


removeImage?.addEventListener("click", function() {

    selectedFile = null;

    imageInput.value = "";

    imagePreview.src = "";

    setHidden("previewContainer", true);

});


uploadArea?.addEventListener("dragover", function(event) {

    event.preventDefault();

    uploadArea.classList.add("dragging");

});


uploadArea?.addEventListener("dragleave", function() {

    uploadArea.classList.remove("dragging");

});


uploadArea?.addEventListener("drop", function(event) {

    event.preventDefault();

    uploadArea.classList.remove("dragging");

    displayImage(event.dataTransfer.files[0]);

});


// ==========================================
// AI IMAGE ANALYSIS
// ==========================================

uploadForm?.addEventListener("submit", async function(event) {

    event.preventDefault();

    const errorBox = getElement("errorMessage");

    const analyzeBtn = getElement("analyzeBtn");

    if (errorBox) {

        errorBox.classList.add("hidden");

    }

    if (!selectedFile) {

        if (errorBox) {

            errorBox.textContent =
                "Please upload a cotton leaf image first.";

            errorBox.classList.remove("hidden");

        }

        return;

    }

    const formData = new FormData();

    formData.append("image", selectedFile);

    setHidden("loading", false);

    analyzeBtn.disabled = true;

    analyzeBtn.textContent = "Analyzing...";

    try {

        const response = await fetch("/analyze", {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Prediction failed."
            );

        }

        displayResults(data);

    } catch(error) {

        if (errorBox) {

            errorBox.textContent = error.message;

            errorBox.classList.remove("hidden");

        }

    } finally {

        setHidden("loading", true);

        analyzeBtn.disabled = false;

        analyzeBtn.textContent = "Analyze Leaf";

    }

});


// ==========================================
// DISPLAY PREDICTION RESULTS
// ==========================================

function displayResults(data) {

    setHidden("resultSection", false);

    getElement("predictionTitle").textContent =

        String(data.prediction || "Unknown")
            .replaceAll("_", " ");

    getElement("predictionStatus").textContent =

        "Status: " + (data.status || "Not available");

    getElement("confidenceValue").textContent =

        Number(data.confidence).toFixed(2) + "%";

    getElement("stage1Value").textContent =

        data.stage1_prediction ?? "Not available";

    getElement("stage2Value").textContent =

        data.stage2_prediction ?? "Not required";

    renderMetrics(
        "probabilityList",
        data.class_probabilities
    );

    renderMetrics(
        "prototypeList",
        data.prototype_similarities
    );

    getElement("feedbackMessage").textContent = "";

    setHidden("correctionArea", true);

    // New prediction means previous location context
    // and conversation should be reset.

    resetLocation();

    resetChatInterface();

    getElement("chatDisease").textContent =
        data.prediction || "Unknown";

    getElement("chatLocation").textContent =
        "Not selected";

    getElement("resultSection").scrollIntoView({

        behavior: "smooth",

        block: "start"

    });

}


// ==========================================
// MODEL METRICS
// ==========================================

function renderMetrics(elementId, values) {

    const container = getElement(elementId);

    if (!container) return;

    container.innerHTML = "";

    if (!values || Object.keys(values).length === 0) {

        container.textContent =
            "Not available for this prediction.";

        return;

    }

    Object.entries(values)

        .sort((a, b) => Number(b[1]) - Number(a[1]))

        .forEach(([label, value]) => {

            const row = document.createElement("div");

            row.className = "probability-row";

            const numericValue = Number(value);

            const percentage = Math.max(

                0,

                Math.min(

                    100,

                    numericValue <= 1
                        ? numericValue * 100
                        : numericValue

                )

            );

            const labelContainer = document.createElement("div");

            labelContainer.className = "probability-label";

            const name = document.createElement("span");

            name.textContent = label.replaceAll("_", " ");

            const number = document.createElement("strong");

            number.textContent = numericValue.toFixed(4);

            labelContainer.appendChild(name);

            labelContainer.appendChild(number);

            const track = document.createElement("div");

            track.className = "progress-track";

            const fill = document.createElement("div");

            fill.className = "progress-fill";

            fill.style.width = percentage + "%";

            track.appendChild(fill);

            row.appendChild(labelContainer);

            row.appendChild(track);

            container.appendChild(row);

        });

}


// ==========================================
// LOCATION FEATURE
// MANUAL SEARCH + LEAFLET
// ==========================================

const manualLocation = getElement("manualLocation");

const searchLocationBtn = getElement("searchLocationBtn");

const mapContainer = getElement("mapContainer");

const selectedLocation = getElement("selectedLocation");

const confirmLocationBtn = getElement("confirmLocationBtn");

const confirmationMessage = getElement("confirmationMessage");

let locationMap = null;

let locationMarker = null;

let selectedCoordinates = null;

let selectedAddress = "";

let confirmedLocation = false;


// ==========================================
// LOCATION ERROR
// ==========================================

function showLocationError(message) {

    const box = getElement("locationError");

    if (!box) return;

    box.textContent = message;

    box.classList.remove("hidden");

}


function clearLocationError() {

    setHidden("locationError", true);

}


// ==========================================
// RESET LOCATION
// ==========================================

function resetLocation() {

    selectedCoordinates = null;

    selectedAddress = "";

    confirmedLocation = false;

    setHidden("mapContainer", true);

    setHidden("locationResults", true);

    if (selectedLocation) {

        selectedLocation.textContent = "";

    }

    if (confirmationMessage) {

        confirmationMessage.textContent = "";

        confirmationMessage.classList.remove(
            "success-message",
            "error-message"
        );

    }

    clearLocationError();

    getElement("chatLocation").textContent =
        "Not selected";

    if (locationMarker && locationMap) {

        locationMap.removeLayer(locationMarker);

        locationMarker = null;

    }

}


// ==========================================
// INITIALIZE MAP
// ==========================================

function initializeMap(latitude, longitude) {

    setHidden("mapContainer", false);

    if (!locationMap) {

        locationMap = L.map("locationMap").setView(

            [latitude, longitude],

            13

        );

        L.tileLayer(

            "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",

            {

                attribution:
                    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',

                maxZoom: 19

            }

        ).addTo(locationMap);

    } else {

        locationMap.setView(

            [latitude, longitude],

            13

        );

    }

    if (locationMarker) {

        locationMarker.setLatLng([latitude, longitude]);

    } else {

        locationMarker = L.marker(

            [latitude, longitude],

            { draggable: true }

        ).addTo(locationMap);

        locationMarker.on("dragend", async function() {

            const position = locationMarker.getLatLng();

            await updateSelectedLocation(

                position.lat,

                position.lng

            );

        });

    }

    selectedCoordinates = {

        latitude: latitude,

        longitude: longitude

    };

    confirmedLocation = false;

    setTimeout(function() {

        locationMap.invalidateSize();

    }, 200);

}


// ==========================================
// REVERSE GEOCODING
// ==========================================

async function reverseGeocode(latitude, longitude) {

    const url =

        "https://nominatim.openstreetmap.org/reverse" +

        "?format=jsonv2" +

        "&addressdetails=1" +

        "&lat=" + encodeURIComponent(latitude) +

        "&lon=" + encodeURIComponent(longitude);

    const response = await fetch(url);

    if (!response.ok) {

        throw new Error("Unable to identify selected address.");

    }

    const data = await response.json();

    return data.display_name || "Selected location";

}


// ==========================================
// UPDATE LOCATION
// ==========================================

async function updateSelectedLocation(latitude, longitude) {

    selectedCoordinates = {

        latitude: latitude,

        longitude: longitude

    };

    confirmedLocation = false;

    selectedAddress = "Identifying location...";

    selectedLocation.textContent = selectedAddress;

    if (confirmationMessage) {

        confirmationMessage.textContent = "";

    }

    try {

        selectedAddress = await reverseGeocode(

            latitude,

            longitude

        );

        selectedLocation.textContent =
            "Selected location: " + selectedAddress;

    } catch(error) {

        selectedAddress =
            latitude.toFixed(5) + ", " +
            longitude.toFixed(5);

        selectedLocation.textContent =
            "Coordinates: " + selectedAddress;

    }

}


// ==========================================
// MANUAL LOCATION SEARCH
// ==========================================

searchLocationBtn?.addEventListener("click", async function() {

    clearLocationError();

    const query = manualLocation.value.trim();

    if (!query) {

        showLocationError(
            "Please enter your village, town or district."
        );

        return;

    }

    searchLocationBtn.disabled = true;

    searchLocationBtn.textContent = "Searching...";

    try {

        const url =

            "https://nominatim.openstreetmap.org/search" +

            "?format=jsonv2" +

            "&limit=5" +

            "&addressdetails=1" +

            "&countrycodes=in" +

            "&q=" + encodeURIComponent(query);

        const response = await fetch(url);

        if (!response.ok) {

            throw new Error(
                "Location search service is unavailable."
            );

        }

        const results = await response.json();

        if (!results.length) {

            throw new Error(
                "Location not found. Try a nearby town or district."
            );

        }

        // Show multiple results instead of blindly selecting
        // the first matching place.

        const options = getElement("locationOptions");

        options.innerHTML = "";

        results.forEach(function(place) {

            const button = document.createElement("button");

            button.type = "button";

            button.className = "location-option";

            button.textContent = place.display_name;

            button.addEventListener("click", async function() {

                const latitude = parseFloat(place.lat);

                const longitude = parseFloat(place.lon);

                if (
                    !Number.isFinite(latitude) ||
                    !Number.isFinite(longitude)
                ) {

                    showLocationError("Invalid coordinates.");

                    return;

                }

                setHidden("locationResults", true);

                initializeMap(latitude, longitude);

                await updateSelectedLocation(
                    latitude,
                    longitude
                );

            });

            options.appendChild(button);

        });

        setHidden("locationResults", false);

    } catch(error) {

        showLocationError(error.message);

    } finally {

        searchLocationBtn.disabled = false;

        searchLocationBtn.textContent = "Search Location";

    }

});


// ==========================================
// CONFIRM LOCATION AND SAVE TO FLASK
// ==========================================

confirmLocationBtn?.addEventListener("click", async function() {

    if (!selectedCoordinates) {

        showLocationError("Please select a location first.");

        return;

    }

    confirmLocationBtn.disabled = true;

    confirmLocationBtn.textContent = "Saving...";

    try {

        const response = await fetch("/set-location", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify({

                latitude: selectedCoordinates.latitude,

                longitude: selectedCoordinates.longitude,

                address: selectedAddress

            })

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Could not save location."
            );

        }

        confirmedLocation = true;

        confirmationMessage.textContent =
            "Location confirmed successfully! Weather-aware recommendations are enabled.";

        confirmationMessage.classList.remove("error-message");

        confirmationMessage.classList.add("success-message");

        getElement("chatLocation").textContent =
            selectedAddress;

    } catch(error) {

        confirmationMessage.textContent = error.message;

        confirmationMessage.classList.remove("success-message");

        confirmationMessage.classList.add("error-message");

    } finally {

        confirmLocationBtn.disabled = false;

        confirmLocationBtn.textContent = "Confirm Location";

    }

});


// ==========================================
// FEEDBACK
// ==========================================

function showCorrection() {

    setHidden("correctionArea", false);

}


async function sendFeedback(answer) {

    let correctedLabel = null;

    if (answer === "no") {

        correctedLabel =
            getElement("correctedLabel").value;

    }

    try {

        const response = await fetch("/feedback", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify({

                answer: answer,

                corrected_label: correctedLabel

            })

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Could not submit feedback."
            );

        }

        getElement("feedbackMessage").textContent =
            data.message;

        setHidden("correctionArea", true);

    } catch(error) {

        getElement("feedbackMessage").textContent =
            error.message;

    }

}


// ==========================================
// COTTONSENSE AI CHATBOT
// ==========================================

const chatMessages = getElement("chatMessages");

const chatInput = getElement("chatInput");

const chatSendBtn = getElement("chatSendBtn");

const chatLoading = getElement("chatLoading");

const clearChatBtn = getElement("clearChatBtn");

let chatBusy = false;


// ==========================================
// ADD CHAT MESSAGE
// ==========================================

function addChatMessage(message, sender) {

    if (!chatMessages) return;

    const messageBox = document.createElement("div");

    messageBox.className =
        "chat-message " +
        (sender === "user"
            ? "user-message"
            : "bot-message");

    const label = document.createElement("div");

    label.className = "message-label";

    label.textContent =
        sender === "user" ? "You" : "CottonSense AI";

    const content = document.createElement("div");

    content.className = "message-content";

    content.textContent = message;

    messageBox.appendChild(label);

    messageBox.appendChild(content);

    chatMessages.appendChild(messageBox);

    chatMessages.scrollTop = chatMessages.scrollHeight;

}


// ==========================================
// SEND CHAT MESSAGE
// ==========================================

async function sendChatMessage(message = null) {

    if (chatBusy || !chatInput) return;

    const question = String(
        message || chatInput.value
    ).trim();

    if (!question) return;

    addChatMessage(question, "user");

    chatInput.value = "";

    chatBusy = true;

    chatSendBtn.disabled = true;

    setHidden("chatLoading", false);

    try {

        const response = await fetch("/chat", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify({

                message: question

            })

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Unable to get a response."
            );

        }

        addChatMessage(data.answer, "bot");

        if (data.context) {

            getElement("chatDisease").textContent =
                data.context.disease || "Not available";

            getElement("chatLocation").textContent =
                data.context.location || "Not selected";

        }

    } catch(error) {

        addChatMessage(error.message, "bot");

    } finally {

        chatBusy = false;

        chatSendBtn.disabled = false;

        setHidden("chatLoading", true);

        chatInput.focus();

    }

}


// ==========================================
// CHAT SEND BUTTON
// ==========================================

chatSendBtn?.addEventListener("click", function() {

    sendChatMessage();

});


// ==========================================
// ENTER TO SEND
// ==========================================

chatInput?.addEventListener("keydown", function(event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        sendChatMessage();

    }

});


// ==========================================
// SUGGESTED QUESTIONS
// ==========================================

document.querySelectorAll(".chat-suggestion").forEach(button => {

    button.addEventListener("click", function() {

        sendChatMessage(this.dataset.question);

    });

});


// ==========================================
// RESET CHAT INTERFACE
// ==========================================

function resetChatInterface() {

    if (!chatMessages) return;

    chatMessages.innerHTML = "";

    addChatMessage(
        "Hello! I am your CottonSense AI Farming Assistant. How can I help you?",
        "bot"
    );

}


// ==========================================
// CLEAR CHAT
// ==========================================

clearChatBtn?.addEventListener("click", async function() {

    try {

        const response = await fetch("/chat/reset", {

            method: "POST"

        });

        if (!response.ok) {

            throw new Error("Unable to clear conversation.");

        }

        resetChatInterface();

    } catch(error) {

        alert(error.message);

    }

});