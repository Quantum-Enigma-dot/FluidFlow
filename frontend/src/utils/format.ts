export function formatScientific(value: number): string {
  if (value === 0) {
    return "0";
  }

  if (Math.abs(value) >= 1000 || Math.abs(value) < 0.01) {
    return value.toExponential(3);
  }

  return value.toFixed(4);
}

export function formatPercentage(value: number): string {
  return `${(value * 100).toFixed(2)}%`;
}

export function toFlowClass(className: string): string {
  return className.trim().toLowerCase();
}
