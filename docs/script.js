
const API_URL = "https://customer-support-intelligence-ml.onrender.com";

// Customer satisfaction prediction
async function predictSatisfaction() {
    const age = document.getElementById("age").value;
    const ticketType = document.getElementById("ticketType").value;
    const priority = document.getElementById("priority").value;
    const result = document.getElementById("satisfactionResult");

    if (!age || age < 1 || age > 120) {
        result.textContent = "Please enter a valid customer age.";
        return;
    }

    result.textContent = "Getting prediction...";

    try {
        const response = await fetch(`${API_URL}/predict/satisfaction`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                age: Number(age),
                ticket_type: ticketType,
                priority: priority
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        result.textContent =
            `Predicted satisfaction: ${data.prediction}`;

    } catch (error) {
        console.error("Satisfaction API Error:", error);
        result.textContent = `Error: ${error.message}`;
    }
}


// Resolution interval prediction
async function predictResolution() {
    const age = document.getElementById("resolutionAge").value;
    const priority = document.getElementById("resolutionPriority").value;
    const result = document.getElementById("resolutionResult");

    if (!age || age < 1 || age > 120) {
        result.textContent = "Please enter a valid customer age.";
        return;
    }

    result.textContent = "Getting estimate...";

    try {
        const response = await fetch(`${API_URL}/predict/resolution`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                age: Number(age),
                priority: priority
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        result.textContent =
            `Estimated response-to-resolution interval: ${data.prediction} hours`;

    } catch (error) {
        console.error("Resolution API Error:", error);
        result.textContent = `Error: ${error.message}`;
    }
}


// Customer segmentation chart
const chartElement = document.getElementById("segmentChart");

if (chartElement) {
    new Chart(chartElement, {
        type: "doughnut",
        data: {
            labels: [
                "Low Engagement",
                "Medium Engagement",
                "High Engagement"
            ],
            datasets: [{
                label: "Customers",
                data: [4217, 3966, 137],
                backgroundColor: [
                    "#2563eb",
                    "#0d9488",
                    "#f59e0b"
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    position: "bottom"
                },
                title: {
                    display: true,
                    text: "Customer Segment Distribution"
                }
            }
        }
    });
}

