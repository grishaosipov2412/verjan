export default function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  const defaultModel = process.env.DEFAULT_MODEL || "meta/llama-3.1-70b-instruct";
  return res.status(200).json({
    object: "list",
    data: [
      {
        id: defaultModel,
        object: "model",
        created: Math.floor(Date.now() / 1000),
        owned_by: "nvidia-nim",
      },
    ],
  });
}
