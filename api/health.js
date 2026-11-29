const model = require("../models/iris_vercel_forest.json");

module.exports = function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "GET") {
    res.setHeader("Allow", "GET");
    return res.status(405).json({ error: "Use GET." });
  }
  return res.status(200).json({
    status: "ok",
    model: model.source,
    algorithm: model.algorithm,
    classes: model.classes.length,
    trees: model.trees.length,
  });
};
