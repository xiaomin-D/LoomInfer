//! Adaptive speculative decoding `draft_k` controller driven by an EMA of
//! accepted token length per step.

#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    max_draft_k: u32,
    current_k: u32,
    ema_accept_x100: u32,
    steps_at_zero: u32,
    consecutive_low: u32,
}

impl AdaptiveDraftController {
    pub fn new(max_draft_k: u32, initial_k: u32) -> Self {
        let clamped_init = initial_k.min(max_draft_k);
        let init_ema = if clamped_init == 0 {
            100
        } else {
            (clamped_init.min(2) + 1) * 100
        };
        Self {
            max_draft_k,
            current_k: clamped_init,
            ema_accept_x100: init_ema,
            steps_at_zero: 0,
            consecutive_low: 0,
        }
    }

    pub fn current_k(&self) -> u32 {
        self.current_k
    }

    pub fn max_draft_k(&self) -> u32 {
        self.max_draft_k
    }

    pub fn ema_accept_len(&self) -> f64 {
        self.ema_accept_x100 as f64 / 100.0
    }

    /// Observe `accepted_tokens` (`>= 1`) from a speculative decode step and
    /// update `current_k` in `[0, max_draft_k]`.
    pub fn observe(&mut self, accepted_tokens: u32) -> u32 {
        if self.max_draft_k == 0 {
            self.current_k = 0;
            return 0;
        }
        let sample = accepted_tokens.max(1) * 100;
        self.ema_accept_x100 = (self.ema_accept_x100 * 3 + sample) / 4;

        if self.current_k == 0 {
            self.steps_at_zero += 1;
            if self.steps_at_zero >= 8 {
                self.current_k = 1.min(self.max_draft_k);
                self.steps_at_zero = 0;
                self.consecutive_low = 0;
            }
            return self.current_k;
        }

        if accepted_tokens <= 1 {
            self.consecutive_low += 1;
        } else {
            self.consecutive_low = 0;
        }

        let upscale_threshold = self.current_k * 75 + 75;
        if accepted_tokens > self.current_k && self.current_k < self.max_draft_k {
            self.current_k = (self.current_k + 2).min(self.max_draft_k);
        } else if self.ema_accept_x100 >= upscale_threshold && self.current_k < self.max_draft_k {
            self.current_k += 1;
        } else if self.consecutive_low >= 6 && self.ema_accept_x100 <= 115 {
            self.current_k = 0;
            self.steps_at_zero = 0;
        } else if (self.ema_accept_x100 < 150 && self.current_k > 2)
            || (self.consecutive_low >= 4 && self.ema_accept_x100 < 130 && self.current_k > 1)
        {
            self.current_k -= 1;
        }

        self.current_k = self.current_k.min(self.max_draft_k);
        self.current_k
    }
}
