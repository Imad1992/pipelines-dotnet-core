using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace pipelines_dotnet_core.Services
{
    /// <summary>
    /// Lightweight text anomaly detector trained on "normal" text.
    /// It uses a character n-gram language model (3-5 grams by default) and flags text whose
    /// average negative log-likelihood is unusually high compared to training examples.
    /// </summary>
    public static class TextAnomalyDetector
    {
        public static TextAnomalyDetectorModel Train(
            IEnumerable<string> normalTexts,
            TextAnomalyDetectorOptions? options = null)
        {
            if (normalTexts is null) throw new ArgumentNullException(nameof(normalTexts));
            options ??= new TextAnomalyDetectorOptions();

            var texts = normalTexts
                .Select(t => Normalize(t, options))
                .Where(t => !string.IsNullOrWhiteSpace(t))
                .ToArray();

            if (texts.Length == 0)
            {
                throw new ArgumentException("Training corpus is empty after normalization.", nameof(normalTexts));
            }

            var counts = new Dictionary<string, int>(StringComparer.Ordinal);
            long totalCount = 0;

            foreach (var text in texts)
            {
                foreach (var gram in ExtractNGrams(text, options.NGramMin, options.NGramMax))
                {
                    if (counts.TryGetValue(gram, out var c))
                        counts[gram] = c + 1;
                    else
                        counts[gram] = 1;

                    totalCount++;
                }
            }

            if (totalCount == 0)
            {
                throw new ArgumentException("Training corpus is too small to produce any n-grams.", nameof(normalTexts));
            }

            var model = new TextAnomalyDetectorModel(
                options: options,
                ngramCounts: counts,
                totalNgramCount: totalCount);

            // Calibrate threshold using training-score distribution.
            var trainScores = texts.Select(model.Score).ToArray();
            var mean = trainScores.Average();
            var variance = trainScores.Length > 1
                ? trainScores.Select(s => (s - mean) * (s - mean)).Average()
                : 0.0;
            var stdDev = Math.Sqrt(variance);
            var threshold = mean + options.ThresholdStdDevs * stdDev;

            return model.WithCalibration(mean, stdDev, threshold);
        }

        private static string Normalize(string? text, TextAnomalyDetectorOptions options)
        {
            if (string.IsNullOrWhiteSpace(text)) return string.Empty;
            var s = text;
            if (options.Trim) s = s.Trim();
            if (options.Lowercase) s = s.ToLowerInvariant();
            if (options.NormalizeWhitespace)
            {
                var sb = new StringBuilder(s.Length);
                var wasWs = false;
                foreach (var ch in s)
                {
                    var isWs = char.IsWhiteSpace(ch);
                    if (isWs)
                    {
                        if (!wasWs) sb.Append(' ');
                        wasWs = true;
                        continue;
                    }

                    sb.Append(ch);
                    wasWs = false;
                }
                s = sb.ToString();
            }

            if (options.MaxTextLength > 0 && s.Length > options.MaxTextLength)
            {
                s = s[..options.MaxTextLength];
            }

            return s;
        }

        private static IEnumerable<string> ExtractNGrams(string text, int minN, int maxN)
        {
            // Pad so that start/end patterns influence likelihood.
            // Example: "abc" => "⟂⟂abc⟂⟂" (for minN=3)
            var pad = new string('⟂', Math.Max(0, minN - 1));
            var t = pad + text + pad;

            for (var n = minN; n <= maxN; n++)
            {
                if (t.Length < n) continue;
                for (var i = 0; i <= t.Length - n; i++)
                {
                    yield return t.Substring(i, n);
                }
            }
        }

        internal static IEnumerable<string> ExtractNGramsForModel(string normalizedText, TextAnomalyDetectorOptions options) =>
            ExtractNGrams(normalizedText, options.NGramMin, options.NGramMax);

        internal static string NormalizeForModel(string? text, TextAnomalyDetectorOptions options) =>
            Normalize(text, options);
    }

    public sealed class TextAnomalyDetectorOptions
    {
        public int NGramMin { get; init; } = 3;
        public int NGramMax { get; init; } = 5;
        public double Alpha { get; init; } = 0.1; // Laplace smoothing strength
        public double ThresholdStdDevs { get; init; } = 3.0;

        public bool Lowercase { get; init; } = true;
        public bool Trim { get; init; } = true;
        public bool NormalizeWhitespace { get; init; } = true;

        /// <summary>0 = no limit.</summary>
        public int MaxTextLength { get; init; } = 20_000;
    }

    public sealed class TextAnomalyDetectorModel
    {
        private readonly TextAnomalyDetectorOptions _options;
        private readonly IReadOnlyDictionary<string, int> _counts;
        private readonly long _totalCount;
        private readonly int _vocabSize;

        public double CalibrationMean { get; }
        public double CalibrationStdDev { get; }
        public double Threshold { get; }

        internal TextAnomalyDetectorModel(
            TextAnomalyDetectorOptions options,
            IReadOnlyDictionary<string, int> ngramCounts,
            long totalNgramCount,
            double calibrationMean = double.NaN,
            double calibrationStdDev = double.NaN,
            double threshold = double.NaN)
        {
            _options = options ?? throw new ArgumentNullException(nameof(options));
            _counts = ngramCounts ?? throw new ArgumentNullException(nameof(ngramCounts));
            _totalCount = totalNgramCount;
            _vocabSize = Math.Max(1, _counts.Count);

            CalibrationMean = calibrationMean;
            CalibrationStdDev = calibrationStdDev;
            Threshold = threshold;
        }

        internal TextAnomalyDetectorModel WithCalibration(double mean, double stdDev, double threshold) =>
            new TextAnomalyDetectorModel(_options, _counts, _totalCount, mean, stdDev, threshold);

        /// <summary>
        /// Returns average negative log-likelihood (nats) per n-gram.
        /// Higher means more anomalous relative to the trained "normal" corpus.
        /// </summary>
        public double Score(string? text)
        {
            var normalized = TextAnomalyDetector.NormalizeForModel(text, _options);
            if (string.IsNullOrWhiteSpace(normalized)) return double.PositiveInfinity;

            var grams = TextAnomalyDetector.ExtractNGramsForModel(normalized, _options).ToArray();
            if (grams.Length == 0) return double.PositiveInfinity;

            var alpha = _options.Alpha;
            var denom = _totalCount + alpha * _vocabSize;

            double nll = 0.0;
            foreach (var g in grams)
            {
                var count = _counts.TryGetValue(g, out var c) ? c : 0;
                var p = (count + alpha) / denom;
                nll += -Math.Log(p);
            }

            return nll / grams.Length;
        }

        public TextAnomalyResult Detect(string? text)
        {
            var score = Score(text);
            var threshold = Threshold;
            var isAnomalous = !double.IsNaN(threshold) && score > threshold;
            return new TextAnomalyResult(isAnomalous, score, threshold);
        }
    }

    public readonly record struct TextAnomalyResult(bool IsAnomalous, double Score, double Threshold);
}

