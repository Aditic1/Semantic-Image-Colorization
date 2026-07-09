import axios from "axios";

const BASE_URL = "http://localhost:8000";

const api = axios.create({ baseURL: BASE_URL });

export const MODEL_FAMILIES = [
  { label: "DynamicUNet", l1: "dynamic_l1", gan: "dynamic_gan" },
  {
    label: "CLIP + DynamicUNet",
    l1: "clip_dynamic_l1",
    gan: "clip_dynamic_gan",
  },
  { label: "CLIP + Custom UNet", l1: "clip_custom_l1", gan: "clip_custom_gan" },
  { label: "CLIP + ResNet UNet", l1: "clip_resnet_l1", gan: "clip_resnet_gan" },
];

export const DEFAULT_FAMILY = MODEL_FAMILIES[0];

export const getDemo = async (n = 5, model, seed = null) => {
  const params = { n, model };
  if (seed !== null) params.seed = seed;
  const res = await api.get("/demo", { params });
  return res.data;
};

export const colorizeImage = async (file, model = "dynamic_gan") => {
  const formData = new FormData();
  formData.append("file", file);
  const res = await api.post(`/colorize?model=${model}`, formData);
  return res.data;
};

export const getUncertainty = async (file) => {
  const formData = new FormData();
  formData.append("file", file);
  const res = await api.post("/uncertainty", formData);
  return res.data;
};

export const getDiffusionSamples = async (file, nSamples = 2) => {
  const formData = new FormData();
  formData.append("file", file);
  const res = await api.post(`/diffusion?n_samples=${nSamples}`, formData);
  return res.data;
};

export const getGrid = async (
  n = 25,
  models = ["dynamic_gan"],
  seed = null,
  category = null,
) => {
  const params = { n, models: models.join(",") };
  if (seed !== null) params.seed = seed;
  if (category) params.category = category;
  const res = await api.get("/grid", { params });
  return res.data;
};

export const getCategories = async () => {
  const res = await api.get("/categories");
  return res.data;
};
