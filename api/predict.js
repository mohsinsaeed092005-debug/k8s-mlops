const model = require("../models/iris_vercel_forest.json");

const SPECIES = {
  0: "Iris setosa",
  1: "Iris versicolor",
  2: "Iris virginica",
};

function responseError(res, status, message) {
  res.status(status).json({ error: message });
}

function makeFeatures(measurements) {
  if (!Array.isArray(measurements) || ![4, 10].includes(measurements.length)) {
    throw new Error("Send four Iris measurements, or one row of ten model features.");
  }
  const values = measurements.map(Number);
  if (values.some((value) => !Number.isFinite(value))) {
    throw new Error("Every measurement must be a finite number.");
  }
  if (values.length === 10) return values;
  if (values.some((value) => value < 0 || value > 10)) {
    throw new Error("Iris measurements must be between 0 and 10 cm.");
  }

  const [sepalLength, sepalWidth, petalLength, petalWidth] = values;
  const ratio = (numerator, denominator) => denominator === 0 ? 0 : numerator / denominator;
  return [
    sepalLength,
    sepalWidth,
    petalLength,
    petalWidth,
    sepalLength * sepalWidth,
    petalLength * petalWidth,
    ratio(sepalLength, sepalWidth),
    ratio(petalLength, petalWidth),
    sepalLength + petalLength,
    sepalWidth + petalWidth,
  ];
}

function probabilitiesForTree(tree, features) {
  let node = 0;
  let steps = 0;
  while (tree.left[node] !== -1) {
    const featureIndex = tree.feature[node];
    node = features[featureIndex] <= tree.threshold[node]
      ? tree.left[node]
      : tree.right[node];
    if (++steps > tree.left.length) throw new Error("Invalid model tree.");
  }
  const counts = tree.values[node];
  const total = counts.reduce((sum, count) => sum + count, 0);
  if (total <= 0) return counts.map(() => 0);
  return counts.map((count) => count / total);
}

function predict(features) {
  const classes = model.classes;
  const probabilities = classes.map(() => 0);
  for (const tree of model.trees) {
    const treeProbabilities = probabilitiesForTree(tree, features);
    treeProbabilities.forEach((probability, index) => {
      probabilities[index] += probability / model.trees.length;
    });
  }
  const bestIndex = probabilities.reduce(
    (best, probability, index) => probability > probabilities[best] ? index : best,
    0,
  );
  const label = Number(classes[bestIndex]);
  return {
    predictions: [label],
    species: [SPECIES[label] || "Unknown Iris class"],
    confidence: [probabilities[bestIndex]],
    probabilities: [probabilities],
  };
}

module.exports = function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return responseError(res, 405, "Use POST with JSON measurements.");
  }

  try {
    const body = req.body || {};
    const inputs = body.measurements ?? body.inputs;
    const row = Array.isArray(inputs?.[0]) ? inputs[0] : inputs;
    return res.status(200).json(predict(makeFeatures(row)));
  } catch (error) {
    return responseError(res, 400, error.message || "Invalid prediction request.");
  }
};
