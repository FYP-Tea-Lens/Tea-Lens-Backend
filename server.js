const express = require("express");
const cors = require("cors");
const multer = require("multer");
const axios = require("axios");

const app = express();
app.use(cors());
const upload = multer();

app.post("/scan", upload.single("file"), async (req, res) => {
  try {
    const fileBuffer = req.file.buffer;

    const response = await axios.post(
      "http://127.0.0.1:8001/predict",
      fileBuffer,
      {
        headers: {
          "Content-Type": "application/octet-stream",
        },
      }
    );

    res.json(response.data);

  } catch (error) {
    console.error(error);
    res.status(500).json({ error: "Prediction failed" });
  }
});

app.listen(8000, () => {
  console.log("Node server running on port 8000");
});
