/** Rewards only useful exceed activations, measured by speed gained shortly after activation. */
export class ExceedRewardTracker {
  private active = false;
  private windowSteps = 0;
  private cooldownSteps = 0;
  private startKmh = 0;
  private peakKmh = 0;
  /** Speed gained during the last completed exceed window (km/h). */
  lastGain = 0;
  /** True for the decision on which the last exceed window closed. */
  justEnded = false;

  reset(active = false): void {
    this.active = active;
    this.windowSteps = 0;
    this.cooldownSteps = 0;
    this.startKmh = 0;
    this.peakKmh = 0;
    this.lastGain = 0;
    this.justEnded = false;
  }

  update(active: boolean, speedBeforeKmh: number, speedAfterKmh: number,
    repeat: number, rewardPerKmh: number): number {
    const decisionSeconds = Math.max(0.016, repeat * 0.016);
    this.justEnded = false;
    if (active && !this.active && this.cooldownSteps === 0) {
      this.windowSteps = Math.max(1, Math.ceil(0.4 / decisionSeconds));
      this.cooldownSteps = Math.ceil(1 / decisionSeconds);
      this.startKmh = speedBeforeKmh;
      this.peakKmh = speedAfterKmh;
    } else if (this.windowSteps > 0) {
      this.peakKmh = Math.max(this.peakKmh, speedAfterKmh);
    }

    if (this.cooldownSteps > 0) this.cooldownSteps--;
    if (this.windowSteps > 0) this.windowSteps--;

    let reward = 0;
    if (this.windowSteps === 0 && this.peakKmh > 0) {
      const gain = this.peakKmh - this.startKmh;
      const usefulGain = Math.min(80, Math.max(0, gain - 8));
      reward = rewardPerKmh * usefulGain;
      this.lastGain = gain;
      this.justEnded = true;
      this.peakKmh = 0;
    }
    this.active = active;
    return reward;
  }
}
