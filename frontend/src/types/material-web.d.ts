import type { DetailedHTMLProps, HTMLAttributes } from "react";

type MWProps = DetailedHTMLProps<HTMLAttributes<HTMLElement>, HTMLElement> & {
  disabled?: boolean;
  selected?: boolean;
  label?: string;
  value?: string | number;
  type?: string;
  min?: string | number;
  max?: string | number;
  step?: string | number;
  placeholder?: string;
  "supporting-text"?: string;
  indeterminate?: boolean;
  elevated?: boolean;
  checked?: boolean;
  icons?: boolean;
  onInput?: (e: any) => void;
  onChange?: (e: any) => void;
  onClick?: (e: any) => void;
};

declare global {
  namespace JSX {
    interface IntrinsicElements {
      "md-filled-button": MWProps;
      "md-filled-tonal-button": MWProps;
      "md-outlined-button": MWProps;
      "md-text-button": MWProps;
      "md-icon-button": MWProps;
      "md-outlined-text-field": MWProps;
      "md-filled-text-field": MWProps;
      "md-linear-progress": MWProps;
      "md-circular-progress": MWProps;
      "md-switch": MWProps;
      "md-filter-chip": MWProps;
      "md-assist-chip": MWProps;
      "md-chip-set": MWProps;
      "md-icon": MWProps;
      "md-divider": MWProps;
    }
  }
}

export {};
