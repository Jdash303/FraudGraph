
const API_URL = "http://127.0.0.1:8000";

let total = 0;
let frauds = 0;
let legitimate = 0;

const historyBody = document.getElementById("historyBody");
const resultBox = document.getElementById("result");
const form = document.getElementById("transactionForm");
const button = document.getElementById("analyzeButton");
const featureFields = document.getElementById("featureFields");
const sampleButton = document.getElementById("sampleButton");

// ========================================
// GENERAR CAMPOS DE ENTRADA
// ========================================

for (let i = 1; i <= 28; i++) {
    const label = document.createElement("label");
    label.textContent = `V${i}`;

    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.required = true;
    input.id = `v${i}`;
    input.placeholder = `Valor de V${i}`;

    label.appendChild(input);
    featureFields.appendChild(label);
}

// Campo Amount
const amountLabel = document.createElement("label");
amountLabel.textContent = "Amount";

const amountInput = document.createElement("input");
amountInput.type = "number";
amountInput.step = "any";
amountInput.min = "0";
amountInput.required = true;
amountInput.id = "amount";
amountInput.placeholder = "Importe";

amountLabel.appendChild(amountInput);
featureFields.appendChild(amountLabel);

// ========================================
// GRÁFICO
// ========================================

const chart = new Chart(
    document.getElementById("distributionChart"),
    {
        type: "doughnut",
        data: {
            labels: ["Fraudes", "Legítimas"],
            datasets: [{
                data: [0, 0],
                backgroundColor: ["#ef4444", "#22c55e"],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    labels: { color: "#e5e7eb" }
                }
            }
        }
    }
);

// ========================================
// EXPLICABILIDAD SHAP
// ========================================

async function displayExplanation(url, body = null) {
    try {
        const options = body
            ? {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(body)
            }
            : {};

        const response = await fetch(url, options);
        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "No se pudo generar la explicación SHAP"
            );
        }

        const lines = data.top_features.map(item => {
            const sign = item.contribution > 0 ? "+" : "";

            return `${item.feature}: ${item.impact} (${sign}${item.contribution})`;
        });

        resultBox.textContent +=
            "\n\nEXPLICACIÓN SHAP\n" +
            "Variables con mayor influencia:\n" +
            lines.join("\n");

    } catch (error) {
        console.error("Error SHAP:", error);

        resultBox.textContent +=
            "\n\nExplicación SHAP no disponible: " +
            error.message;
    }
}

// ========================================
// ACTUALIZAR DASHBOARD
// ========================================

function updateDashboard() {
    document.getElementById("total").textContent = total;
    document.getElementById("frauds").textContent = frauds;
    document.getElementById("legitimate").textContent = legitimate;

    document.getElementById("rate").textContent =
        total > 0
            ? `${((frauds / total) * 100).toFixed(2)}%`
            : "0%";

    chart.data.datasets[0].data = [frauds, legitimate];
    chart.update();
}

// ========================================
// CONSTRUIR FILA DEL HISTORIAL
// ========================================

function addHistoryRow(index, prediction, probability, status) {
    const row = document.createElement("tr");

    const values = [
        `#${index}`,
        prediction,
        `${probability}%`,
        status
    ];

    values.forEach(value => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
    });

    historyBody.prepend(row);
}

// ========================================
// ANALIZAR TRANSACCIÓN MANUAL
// ========================================

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    button.disabled = true;
    button.textContent = "Analizando...";

    const features = {};

    for (let i = 1; i <= 28; i++) {
        features[`V${i}`] = Number(
            document.getElementById(`v${i}`).value
        );
    }

    features.Amount = Number(
        document.getElementById("amount").value
    );

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ features })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Error en la API"
            );
        }

        total++;

        if (data.prediction === "FRAUDE") {
            frauds++;
        } else {
            legitimate++;
        }

        updateDashboard();

        const probability =
            (data.fraud_probability * 100).toFixed(2);

        resultBox.classList.remove("hidden");

        resultBox.textContent =
            `Resultado: ${data.prediction} | ` +
            `Probabilidad de fraude: ${probability}% | ` +
            `Umbral: ${data.threshold}`;

        // Explicación SHAP individual
        await displayExplanation(
            `${API_URL}/explain`,
            { features }
        );

        addHistoryRow(
            total,
            data.prediction,
            probability,
            "Analizada"
        );

    } catch (error) {
        resultBox.classList.remove("hidden");
        resultBox.textContent = `Error: ${error.message}`;

    } finally {
        button.disabled = false;
        button.textContent = "Analizar transacción";
    }
});

// ========================================
// CARGAR HISTORIAL SQLITE
// ========================================

async function loadHistory() {
    try {
        const response = await fetch(`${API_URL}/history`);

        if (!response.ok) {
            throw new Error("No se pudo cargar el historial");
        }

        const data = await response.json();

        total = data.total;

        frauds = data.transactions.filter(
            item => item.prediction === "FRAUDE"
        ).length;

        legitimate = total - frauds;

        historyBody.innerHTML = "";

        data.transactions.forEach(item => {
            const probability =
                (item.fraud_probability * 100).toFixed(2);

            const correct =
                item.actual_class ===
                (item.prediction === "FRAUDE" ? 1 : 0);

            addHistoryRow(
                item.transaction_index,
                item.prediction,
                probability,
                correct ? "Correcta" : "Incorrecta"
            );
        });

        updateDashboard();

    } catch (error) {
        console.error("Error cargando historial:", error);
    }
}

// ========================================
// ANALIZAR TRANSACCIÓN DE PRUEBA
// ========================================

sampleButton.addEventListener("click", async () => {
    sampleButton.disabled = true;
    sampleButton.textContent = "Analizando...";

    try {
        const index = Math.floor(Math.random() * 284807);

        const response = await fetch(
            `${API_URL}/predict-sample/${index}`
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Error en la API"
            );
        }

        total++;

        if (data.prediction === "FRAUDE") {
            frauds++;
        } else {
            legitimate++;
        }

        updateDashboard();

        const probability =
            (data.fraud_probability * 100).toFixed(2);

        resultBox.classList.remove("hidden");

        resultBox.textContent =
            `Transacción #${data.transaction_index} | ` +
            `Predicción: ${data.prediction} | ` +
            `Clase real: ${data.actual_class} | ` +
            `Probabilidad: ${probability}%`;

        // Explicación SHAP de la transacción de prueba
        await displayExplanation(
            `${API_URL}/explain-sample/${index}`
        );

        const correct =
            data.actual_class ===
            (data.prediction === "FRAUDE" ? 1 : 0);

        addHistoryRow(
            data.transaction_index,
            data.prediction,
            probability,
            correct ? "Correcta" : "Incorrecta"
        );

    } catch (error) {
        resultBox.classList.remove("hidden");
        resultBox.textContent = `Error: ${error.message}`;

    } finally {
        sampleButton.disabled = false;
        sampleButton.textContent =
            "Analizar transacción de prueba";
    }
});

// ========================================
// INICIAR DASHBOARD
// ========================================

loadHistory();
