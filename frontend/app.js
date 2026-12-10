// Dashboard Orchestration Logic

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const loadingContainer = document.getElementById('loadingContainer');
    const errorContainer = document.getElementById('errorContainer');
    const errorMessage = document.getElementById('errorMessage');
    const dashboardContent = document.getElementById('dashboardContent');
    const submitBtn = document.getElementById('submitBtn');
    
    // Metrics DOM
    const metricClose = document.getElementById('metricClose');
    const metricLstm = document.getElementById('metricLstm');
    const metricRf = document.getElementById('metricRf');
    const metricVolatility = document.getElementById('metricVolatility');
    const metricLstmRoi = document.getElementById('metricLstmRoi');
    const metricRfRoi = document.getElementById('metricRfRoi');
    const metricHigh = document.getElementById('metricHigh');
    const metricLow = document.getElementById('metricLow');
    const metricBacktest = document.getElementById('metricBacktest');
    const metricBacktestSub = document.getElementById('metricBacktestSub');
    const metricSentiment = document.getElementById('metricSentiment');

    let chartInstance = null;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const ticker = document.getElementById('ticker').value.trim().toUpperCase();
        const companyName = document.getElementById('companyName').value.trim();

        if (!ticker || !companyName) return;

        // Reset UI State
        errorContainer.classList.add('hidden');
        dashboardContent.classList.add('hidden');
        loadingContainer.classList.remove('hidden');
        submitBtn.disabled = true;
        submitBtn.classList.add('opacity-50', 'cursor-not-allowed');

        try {
            // Same origin by default: uvicorn serves this page locally and Vercel
            // routes /api to the backend in production. Opening index.html
            // straight from disk falls back to a local uvicorn on port 8000.
            const API_BASE_URL = window.location.protocol === 'file:' ? 'http://127.0.0.1:8000' : '';

            const response = await fetch(`${API_BASE_URL}/api/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    ticker: ticker,
                    company_name: companyName,
                    horizon: 90
                })
            });

            if (!response.ok) {
                const body = await response.json().catch(() => null);
                throw new Error(body?.detail || `Server error (${response.status})`);
            }

            const data = await response.json();
            
            // Update UI Metrics
            updateMetrics(data);
            
            // Render Statistical Visualization Engine
            renderChart(data);

            // Show Dashboard
            loadingContainer.classList.add('hidden');
            dashboardContent.classList.remove('hidden');

        } catch (error) {
            console.error('Fetch Error:', error);
            errorMessage.textContent = error.message || 'Failed to fetch prediction data. Please check connection to backend.';
            loadingContainer.classList.add('hidden');
            errorContainer.classList.remove('hidden');
        } finally {
            submitBtn.disabled = false;
            submitBtn.classList.remove('opacity-50', 'cursor-not-allowed');
        }
    });

    function updateMetrics(data) {
        const last = (arr) => arr[arr.length - 1];
        const lastClose = last(data.historical_prices);
        const hasLstm = Array.isArray(data.lstm_median_path);

        const formatCurrency = (val) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(val);
        const formatPercent = (val) => new Intl.NumberFormat('en-US', { style: 'percent', minimumFractionDigits: 2 }).format(val);
        const setRoi = (el, target) => {
            const roi = (target - lastClose) / lastClose;
            el.textContent = formatPercent(roi);
            el.className = roi >= 0 ? 'metric-sub accent-pos' : 'metric-sub accent-neg';
        };

        metricClose.textContent = formatCurrency(lastClose);

        // The LSTM only runs when TensorFlow is installed on the server.
        metricLstm.closest('.metric-card').classList.toggle('hidden', !hasLstm);
        if (hasLstm) {
            metricLstm.textContent = formatCurrency(last(data.lstm_median_path));
            setRoi(metricLstmRoi, last(data.lstm_median_path));
        }

        metricRf.textContent = formatCurrency(last(data.rf_median_path));
        setRoi(metricRfRoi, last(data.rf_median_path));

        metricVolatility.textContent = `${formatCurrency(last(data.lower_volatility_bound))} - ${formatCurrency(last(data.upper_volatility_bound))}`;
        metricHigh.textContent = formatCurrency(Math.max(...data.historical_prices));
        metricLow.textContent = formatCurrency(Math.min(...data.historical_prices));

        // Backtest: one-day-ahead RF error vs. a "predict 0% return" baseline.
        const bt = data.backtest;
        const beatsNaive = bt.rmse < bt.naive_rmse;
        metricBacktest.textContent = `${formatPercent(bt.directional_accuracy)} direction`;
        metricBacktestSub.textContent = `RMSE ${bt.rmse.toFixed(4)} vs naive ${bt.naive_rmse.toFixed(4)} (${bt.n_test} days)`;
        metricBacktestSub.className = beatsNaive ? 'metric-sub accent-pos' : 'metric-sub accent-neg';

        metricSentiment.textContent = data.recent_sentiment.toFixed(2);
    }

    function renderChart(data) {
        const ctx = document.getElementById('predictionChart').getContext('2d');

        // State Management - Destroy old chart instance
        if (chartInstance) {
            chartInstance.destroy();
        }

        // Concatenate timelines
        const labels = [...data.historical_dates, ...data.dates];
        
        // Pad future arrays with nulls for historical period so they align correctly
        // Connect the last historical point to the future paths
        const connectHistory = new Array(data.historical_dates.length - 1).fill(null);
        connectHistory.push(data.historical_prices[data.historical_prices.length - 1]);

        // Forecast arrays start at the first *future* date, so append them in full
        // after the anchor point (the last historical close).
        const rfPath = [...connectHistory, ...data.rf_median_path];
        const upperPath = [...connectHistory, ...data.upper_volatility_bound];
        const lowerPath = [...connectHistory, ...data.lower_volatility_bound];
        
        // Historical path padded with nulls for future
        const padFuture = new Array(data.dates.length).fill(null);
        const historicalPath = [...data.historical_prices, ...padFuture];

        chartInstance = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Upper Volatility Bound (95%)',
                        data: upperPath,
                        borderColor: 'rgba(155, 35, 53, 0.35)',
                        borderWidth: 1,
                        borderDash: [4, 4],
                        pointRadius: 0,
                        fill: false,
                        tension: 0.1
                    },
                    {
                        label: 'Lower Volatility Bound (5%)',
                        data: lowerPath,
                        borderColor: 'rgba(155, 35, 53, 0.35)',
                        borderWidth: 1,
                        borderDash: [4, 4],
                        pointRadius: 0,
                        fill: '-1',
                        backgroundColor: 'rgba(155, 35, 53, 0.04)',
                        tension: 0.1
                    },
                    {
                        label: 'Historical Spot Price',
                        data: historicalPath,
                        borderColor: '#1A1410',
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false,
                        tension: 0.1
                    },
                    {
                        label: 'Random Forest Forecast',
                        data: rfPath,
                        borderColor: '#5C3D2E',
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false,
                        tension: 0.1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            color: '#8C7B6E',
                            usePointStyle: true,
                            pointStyleWidth: 16,
                            font: { family: "'JetBrains Mono', monospace", size: 11 },
                            padding: 20
                        }
                    },
                    tooltip: {
                        backgroundColor: '#1A1410',
                        titleColor: '#F9F7F2',
                        bodyColor: '#DDD8CF',
                        borderColor: '#4A3F35',
                        borderWidth: 1,
                        padding: 12,
                        titleFont: { family: "'JetBrains Mono', monospace", size: 11 },
                        bodyFont: { family: "'Hanken Grotesk', sans-serif", size: 13 },
                        callbacks: {
                            label: (ctx) => ` ${ctx.dataset.label}: $${Number(ctx.raw).toFixed(2)}`
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: '#DDD8CF', drawBorder: false },
                        ticks: {
                            color: '#8C7B6E',
                            maxTicksLimit: 10,
                            font: { family: "'JetBrains Mono', monospace", size: 10 }
                        }
                    },
                    y: {
                        grid: { color: '#DDD8CF', drawBorder: false },
                        ticks: {
                            color: '#8C7B6E',
                            font: { family: "'JetBrains Mono', monospace", size: 10 },
                            callback: (v) => '$' + v
                        }
                    }
                }
            }
        });

        // The LSTM line is only drawn when the server returned one.
        if (Array.isArray(data.lstm_median_path)) {
            chartInstance.data.datasets.push({
                label: 'LSTM Forecast',
                data: [...connectHistory, ...data.lstm_median_path],
                borderColor: '#C8A24E',
                borderWidth: 2,
                pointRadius: 0,
                fill: false,
                tension: 0.1
            });
            chartInstance.update();
        }
    }
});
