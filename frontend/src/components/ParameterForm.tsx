import { PredictionRequest } from "../types/contracts";

interface ParameterFormProps {
  values: PredictionRequest;
  loading: boolean;
  onValueChange: (field: keyof PredictionRequest, value: number) => void;
  onSubmit: () => void;
}

const FIELD_META: Array<{
  key: keyof PredictionRequest;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  hint: string;
}> = [
  {
    key: "density",
    label: "Density",
    unit: "kg/m^3",
    min: 0.8,
    max: 1600,
    step: 0.1,
    hint: "Water ~1000, Air ~1.2",
  },
  {
    key: "velocity",
    label: "Velocity",
    unit: "m/s",
    min: 0.01,
    max: 20,
    step: 0.01,
    hint: "Pipeline operations often 0.1-10",
  },
  {
    key: "diameter",
    label: "Diameter",
    unit: "m",
    min: 0.001,
    max: 1.5,
    step: 0.001,
    hint: "Lab tubes to industrial pipes",
  },
  {
    key: "viscosity",
    label: "Viscosity",
    unit: "Pa.s",
    min: 0.00001,
    max: 2,
    step: 0.00001,
    hint: "Water ~0.001 at room temperature",
  },
];

export function ParameterForm({
  values,
  loading,
  onValueChange,
  onSubmit,
}: ParameterFormProps) {
  return (
    <section className="card input-card">
      <div className="card-title-row">
        <h2>Manual Flow Input</h2>
        <span className="chip">Physics + ML</span>
      </div>

      <p className="card-subtitle">
        Enter fluid properties in SI units. The system computes Reynolds number, predicts physics class,
        and compares against the trained ML model.
      </p>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          onSubmit();
        }}
        className="parameter-grid"
      >
        {FIELD_META.map((field) => (
          <label key={field.key} className="field">
            <div className="field-head">
              <span>{field.label}</span>
              <span className="unit">{field.unit}</span>
            </div>

            <input
              type="number"
              min={field.min}
              max={field.max}
              step={field.step}
              value={values[field.key]}
              onChange={(event) => onValueChange(field.key, Number(event.target.value))}
              required
            />

            {(field.key === "velocity" || field.key === "diameter") && (
              <input
                type="range"
                min={field.min}
                max={field.max}
                step={field.step}
                value={values[field.key]}
                onChange={(event) => onValueChange(field.key, Number(event.target.value))}
              />
            )}

            <small>{field.hint}</small>
          </label>
        ))}

        <button type="submit" disabled={loading} className="primary-btn">
          {loading ? "Predicting..." : "Compute and Classify"}
        </button>
      </form>
    </section>
  );
}
