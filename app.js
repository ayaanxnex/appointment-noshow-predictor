const API_URL = "";

const neighbourhoods = [
  "AEROPORTO", "ANDORINHAS", "ANTÔNIO HONÓRIO",
  "ARIOVALDO FAVALESSA", "BARRO VERMELHO", "BELA VISTA",
  "BENTO FERREIRA", "BOA VISTA", "BONFIM", "CARATOÍRA",
  "CENTRO", "COMDUSA", "CONQUISTA", "CONSOLAÇÃO",
  "CRUZAMENTO", "DA PENHA", "DE LOURDES", "DO CABRAL",
  "DO MOSCOSO", "DO QUADRO", "ENSEADA DO SUÁ",
  "ESTRELINHA", "FONTE GRANDE", "FORTE SÃO JOÃO",
  "FRADINHOS", "GOIABEIRAS", "GRANDE VITÓRIA",
  "GURIGICA", "HORTO", "ILHA DAS CAIEIRAS",
  "ILHA DE SANTA MARIA", "ILHA DO BOI", "ILHA DO FRADE",
  "ILHA DO PRÍNCIPE", "ILHAS OCEÂNICAS DE TRINDADE",
  "INHANGUETÁ", "ITARARÉ", "JABOUR", "JARDIM CAMBURI",
  "JARDIM DA PENHA", "JESUS DE NAZARETH", "JOANA D´ARC",
  "JUCUTUQUARA", "MARIA ORTIZ", "MARUÍPE",
  "MATA DA PRAIA", "MONTE BELO", "MORADA DE CAMBURI",
  "MÁRIO CYPRESTE", "NAZARETH", "NOVA PALESTINA",
  "PARQUE INDUSTRIAL", "PARQUE MOSCOSO", "PIEDADE",
  "PONTAL DE CAMBURI", "PRAIA DO CANTO", "PRAIA DO SUÁ",
  "REDENÇÃO", "REPÚBLICA", "RESISTÊNCIA", "ROMÃO",
  "SANTA CECÍLIA", "SANTA CLARA", "SANTA HELENA",
  "SANTA LUÍZA", "SANTA LÚCIA", "SANTA MARTHA",
  "SANTA TEREZA", "SANTO ANDRÉ", "SANTO ANTÔNIO",
  "SANTOS DUMONT", "SANTOS REIS", "SEGURANÇA DO LAR",
  "SOLON BORGES", "SÃO BENEDITO", "SÃO CRISTÓVÃO",
  "SÃO JOSÉ", "SÃO PEDRO", "TABUAZEIRO",
  "UNIVERSITÁRIO", "VILA RUBIM"
];

// DOM elements
const form = document.getElementById("prediction-form-element");
const button = document.getElementById("predict-button");
const errorBox = document.getElementById("error-message");

const emptyState = document.getElementById("empty-state");
const output = document.getElementById("prediction-output");

const apiStatus = document.getElementById("api-status");
const apiDetail = document.getElementById("api-detail");

// Live system clock
function updateClock() {
  const clock = document.getElementById("system-clock");

  if (!clock) return;

  clock.textContent = new Date().toLocaleTimeString("en-GB", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false
  });
}

updateClock();
setInterval(updateClock, 1000);

// Populate neighbourhood options
const neighbourhoodSelect = document.getElementById("neighbourhood");

neighbourhoods.forEach((name) => {
  const option = document.createElement("option");
  option.value = name;
  option.textContent = name;

  if (name === "JARDIM CAMBURI") {
    option.selected = true;
  }

  neighbourhoodSelect.appendChild(option);
});

// Set default appointment dates
function formatLocalDate(date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");

  return `${year}-${month}-${day}`;
}

const today = new Date();
const futureDate = new Date(today);
futureDate.setDate(futureDate.getDate() + 10);

form.elements.scheduled_date.value = formatLocalDate(today);
form.elements.appointment_date.value = formatLocalDate(futureDate);

// API connection health check
async function checkAPI() {
  const apiCard = document.getElementById("api-status-card");
  const apiCardDetail = document.getElementById("api-card-detail");

  try {
    const response = await fetch(`${API_URL}/api/health`);

    if (!response.ok) {
      throw new Error("API health check failed");
    }

    const data = await response.json();

    if (apiStatus) apiStatus.textContent = "Operational";
    if (apiDetail) {
      apiDetail.textContent = `${data.model} model connected`;
    }

    if (apiCard) {
      apiCard.dataset.status = "online";
    }

    if (apiCardDetail) {
      apiCardDetail.textContent = `${data.model} model connected`;
    }

  } catch (error) {
    if (apiStatus) apiStatus.textContent = "Offline";
    if (apiDetail) {
      apiDetail.textContent = "Prediction service unavailable";
    }

    if (apiCard) {
      apiCard.dataset.status = "offline";
    }

    if (apiCardDetail) {
      apiCardDetail.textContent = "Prediction service unavailable";
    }
  }
}

checkAPI();

// Animate number from zero to the predicted probability
function animateNumber(element, target) {
  const duration = 1100;
  const startTime = performance.now();

  function update(currentTime) {
    const progress = Math.min(
      (currentTime - startTime) / duration,
      1
    );

    const eased = 1 - Math.pow(1 - progress, 4);
    const current = target * eased;

    element.textContent = current.toFixed(2);

    if (progress < 1) {
      requestAnimationFrame(update);
    }
  }

  requestAnimationFrame(update);
}

// Display prediction results
function showResult(data) {
  emptyState.hidden = true;
  output.hidden = false;

  const probability = data.no_show_probability * 100;
  const attendance = data.attendance_probability * 100;

  const riskNumber = document.getElementById("risk-number");
  const riskMeter = document.getElementById("risk-meter");

  const decision = document.getElementById("prediction-decision");
  const decisionIcon = document.getElementById("decision-icon");
  const decisionTitle = document.getElementById("decision-title");
  const decisionDescription = document.getElementById("decision-description");

  const resultStatus = document.getElementById("result-status");

  const isNoShow = data.prediction === 1;

  // Animate the percentage
  animateNumber(riskNumber, probability);

  // Animate the risk bar
  riskMeter.style.width = "0%";

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      riskMeter.style.width = `${probability}%`;
    });
  });

  document.getElementById("no-show-value").textContent =
    `${probability.toFixed(2)}%`;

  document.getElementById("attendance-value").textContent =
    `${attendance.toFixed(2)}%`;

  document.getElementById("lead-time").textContent =
    `${data.lead_time_days} days`;

  document.getElementById("threshold-value").textContent =
    `${(data.threshold * 100).toFixed(0)}%`;

  document.getElementById("risk-label").textContent =
    "NO-SHOW PROBABILITY";

  if (isNoShow) {
    if (resultStatus) {
      resultStatus.textContent = "Elevated risk";
    }

    decision.style.background = "rgba(244, 189, 85, .08)";
    decision.style.borderColor = "rgba(244, 189, 85, .3)";

    decisionIcon.textContent = "!";
    decisionIcon.style.color = "#f4bd55";
    decisionIcon.style.background = "rgba(244, 189, 85, .15)";

    decisionTitle.textContent = "Likely to miss appointment";

    decisionDescription.textContent =
      "The predicted no-show probability meets or exceeds the model's decision threshold.";

    riskNumber.style.color = "#f4bd55";
    riskMeter.style.background = "#f4bd55";

  } else {
    if (resultStatus) {
      resultStatus.textContent = "Lower risk";
    }

    decision.style.background = "rgba(180, 234, 76, .07)";
    decision.style.borderColor = "rgba(180, 234, 76, .2)";

    decisionIcon.textContent = "✓";
    decisionIcon.style.color = "#b4ea4c";
    decisionIcon.style.background = "rgba(180, 234, 76, .15)";

    decisionTitle.textContent = "Likely to attend appointment";

    decisionDescription.textContent =
      "The predicted no-show probability is below the model's decision threshold.";

    riskNumber.style.color = "#b4ea4c";
    riskMeter.style.background = "#b4ea4c";
  }

  document.getElementById("results").scrollIntoView({
    behavior: "smooth",
    block: "nearest"
  });
}

// Submit appointment to the trained FastAPI model
form.addEventListener("submit", async (event) => {
  event.preventDefault();

  errorBox.textContent = "";
  errorBox.classList.remove("visible");

  const values = new FormData(form);

  const scheduledDate = values.get("scheduled_date");
  const appointmentDate = values.get("appointment_date");

  // Validate appointment dates
  if (appointmentDate < scheduledDate) {
    errorBox.textContent =
      "Appointment date cannot be before the scheduled date.";

    errorBox.classList.add("visible");
    return;
  }

  // Prepare API payload
  const payload = {
    age: Number(values.get("age")),
    gender: values.get("gender"),
    scholarship: values.has("scholarship") ? 1 : 0,
    hypertension: values.has("hypertension") ? 1 : 0,
    diabetes: values.has("diabetes") ? 1 : 0,
    alcoholism: values.has("alcoholism") ? 1 : 0,
    handicap: Number(values.get("handicap")),
    neighbourhood: values.get("neighbourhood"),
    scheduled_date: scheduledDate,
    appointment_date: appointmentDate
  };

  button.disabled = true;
  button.innerHTML =
    "<span>Analyzing appointment...</span><span>↻</span>";

  try {
    const response = await fetch(`${API_URL}/api/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json"
      },
      body: JSON.stringify(payload)
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : "Please check the entered information."
      );
    }

    showResult(data);

  } catch (error) {
    errorBox.textContent =
      error.message || "Could not connect to the prediction service.";

    errorBox.classList.add("visible");

  } finally {
    button.disabled = false;
    button.innerHTML =
      "<span>RUN PREDICTION</span><span class=\"button-arrow\">↗</span>";
  }
});