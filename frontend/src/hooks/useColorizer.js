import { useState } from "react";
import { colorizeImage, getUncertainty } from "@/services/api";

export function useColorizer() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const colorize = async (file, l1Model, ganModel) => {
    setLoading(true);
    setError(null);
    try {
      const [l1Data, ganData] = await Promise.all([
        colorizeImage(file, l1Model),
        colorizeImage(file, ganModel),
      ]);
      setResult({
        grayscale: l1Data.grayscale,
        l1: l1Data.colorized,
        gan: ganData.colorized,
      });
    } catch (e) {
      setError(e.response?.data?.detail || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const getUncertaintyMap = async (file) => {
    setLoading(true);
    setError(null);
    try {
      const data = await getUncertainty(file);
      setResult(data);
    } catch (e) {
      setError(e.response?.data?.detail || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setResult(null);
    setError(null);
  };

  return { loading, error, result, colorize, getUncertaintyMap, reset };
}
