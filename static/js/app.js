class IrisClassifierApp {
    constructor() {
        this.sliders = {
            sepalLength: document.getElementById('sepal-length'),
            sepalWidth: document.getElementById('sepal-width'),
            petalLength: document.getElementById('petal-length'),
            petalWidth: document.getElementById('petal-width')
        };

        this.valueDisplays = {
            sepalLength: document.getElementById('sepal-length-value'),
            sepalWidth: document.getElementById('sepal-width-value'),
            petalLength: document.getElementById('petal-length-value'),
            petalWidth: document.getElementById('petal-width-value')
        };

        this.resultElements = {
            prediction: document.getElementById('prediction-value'),
            confidence: document.getElementById('confidence-value'),
            accuracy: document.getElementById('accuracy-value'),
            accuracyFill: document.getElementById('accuracy-fill')
        };

        this.probabilityList = document.getElementById('probability-list');
        this.debounceTimer = null;

        this.init();
    }

    init() {
        this.bindEvents();
        this.loadConfig();
        this.loadAccuracy();
        this.predict();
    }

    bindEvents() {
        Object.keys(this.sliders).forEach(key => {
            const slider = this.sliders[key];
            const display = this.valueDisplays[key];

            slider.addEventListener('input', () => {
                display.textContent = slider.value;
            });

            slider.addEventListener('input', () => {
                this.debouncePredict();
            });
        });
    }

    debouncePredict() {
        if (this.debounceTimer) {
            clearTimeout(this.debounceTimer);
        }
        this.debounceTimer = setTimeout(() => {
            this.predict();
        }, 100);
    }

    async loadConfig() {
        try {
            const response = await fetch('/api/config');
            const data = await response.json();

            if (data.success) {
                this.updateSliderRanges(data.feature_ranges);
            }
        } catch (error) {
            console.error('Failed to load config:', error);
        }
    }

    updateSliderRanges(ranges) {
        if (ranges.sepal_length) {
            this.sliders.sepalLength.min = ranges.sepal_length.min;
            this.sliders.sepalLength.max = ranges.sepal_length.max;
            this.updateRangeLabels('sepal-length', ranges.sepal_length.min, ranges.sepal_length.max);
        }
        if (ranges.sepal_width) {
            this.sliders.sepalWidth.min = ranges.sepal_width.min;
            this.sliders.sepalWidth.max = ranges.sepal_width.max;
            this.updateRangeLabels('sepal-width', ranges.sepal_width.min, ranges.sepal_width.max);
        }
        if (ranges.petal_length) {
            this.sliders.petalLength.min = ranges.petal_length.min;
            this.sliders.petalLength.max = ranges.petal_length.max;
            this.updateRangeLabels('petal-length', ranges.petal_length.min, ranges.petal_length.max);
        }
        if (ranges.petal_width) {
            this.sliders.petalWidth.min = ranges.petal_width.min;
            this.sliders.petalWidth.max = ranges.petal_width.max;
            this.updateRangeLabels('petal-width', ranges.petal_width.min, ranges.petal_width.max);
        }
    }

    updateRangeLabels(sliderId, min, max) {
        const sliderItem = this.sliders[sliderId.replace('-', '')]?.closest('.slider-item');
        if (sliderItem) {
            const minLabel = sliderItem.querySelector('.min-label');
            const maxLabel = sliderItem.querySelector('.max-label');
            if (minLabel) minLabel.textContent = `最小值: ${min}`;
            if (maxLabel) maxLabel.textContent = `最大值: ${max}`;
        }
    }

    async loadAccuracy() {
        try {
            const response = await fetch('/api/accuracy');
            const data = await response.json();

            if (data.success) {
                const accuracyPercent = (data.accuracy * 100).toFixed(1);
                this.resultElements.accuracy.textContent = accuracyPercent;
                this.resultElements.accuracyFill.style.width = `${data.accuracy * 100}%`;
            }
        } catch (error) {
            console.error('Failed to load accuracy:', error);
            this.resultElements.accuracy.textContent = '加载失败';
        }
    }

    async predict() {
        const params = new URLSearchParams({
            sepal_length: this.sliders.sepalLength.value,
            sepal_width: this.sliders.sepalWidth.value,
            petal_length: this.sliders.petalLength.value,
            petal_width: this.sliders.petalWidth.value
        });

        try {
            const response = await fetch(`/api/predict?${params}`);
            const data = await response.json();

            if (data.success) {
                this.updatePredictionResult(data);
            } else {
                this.showError(data.error);
            }
        } catch (error) {
            console.error('Prediction error:', error);
            this.showError('网络请求失败');
        }
    }

    updatePredictionResult(data) {
        this.resultElements.prediction.textContent = this.translateFlowerName(data.prediction);
        this.resultElements.confidence.textContent = (data.confidence * 100).toFixed(1) + '%';
        this.updateProbabilityBars(data.probabilities);
    }

    translateFlowerName(name) {
        const translations = {
            'setosa': '山鸢尾 (Setosa)',
            'versicolor': '变色鸢尾 (Versicolor)',
            'virginica': '维吉尼亚鸢尾 (Virginica)'
        };
        return translations[name] || name;
    }

    updateProbabilityBars(probabilities) {
        const items = this.probabilityList.querySelectorAll('.probability-item');

        items.forEach(item => {
            const nameSpan = item.querySelector('.probability-name');
            const bar = item.querySelector('.probability-bar');
            const percentSpan = item.querySelector('.probability-percent');

            const name = nameSpan.textContent.toLowerCase();
            if (probabilities[name] !== undefined) {
                const percent = (probabilities[name] * 100).toFixed(1);
                bar.style.width = `${percent}%`;
                percentSpan.textContent = `${percent}%`;
            }
        });
    }

    showError(message) {
        this.resultElements.prediction.textContent = '预测失败';
        this.resultElements.confidence.textContent = '--';
        console.error('Error:', message);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new IrisClassifierApp();
});
