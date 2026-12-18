//! Incremental stop-sequence detector safe for real-time SSE token streaming.
//!
//! Holds back only the minimal trailing suffix that could be a prefix of a
//! configured stop sequence, emitting all safe text immediately.

#[derive(Debug, Clone)]
pub struct StopSequenceMatcher {
    stops: Vec<String>,
    pending: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopCheck {
    Continue(String),
    Matched {
        emit_before_stop: String,
        matched_stop: String,
    },
}

impl StopSequenceMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            pending: String::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    pub fn push_text(&mut self, delta: &str) -> StopCheck {
        if self.stops.is_empty() {
            return StopCheck::Continue(delta.to_string());
        }
        self.pending.push_str(delta);

        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(idx) = self.pending.find(stop.as_str()) {
                match earliest {
                    Some((best_idx, _)) if idx >= best_idx => {}
                    _ => earliest = Some((idx, stop.as_str())),
                }
            }
        }
        if let Some((idx, stop)) = earliest {
            let emit = self.pending[..idx].to_string();
            let matched_stop = stop.to_string();
            self.pending.clear();
            return StopCheck::Matched {
                emit_before_stop: emit,
                matched_stop,
            };
        }

        let mut hold_bytes = 0usize;
        for stop in &self.stops {
            let max_check = self.pending.len().min(stop.len().saturating_sub(1));
            for len in (1..=max_check).rev() {
                let start = self.pending.len() - len;
                if self.pending.is_char_boundary(start)
                    && stop.is_char_boundary(len)
                    && self.pending[start..] == stop[..len]
                {
                    if len > hold_bytes {
                        hold_bytes = len;
                    }
                    break;
                }
            }
        }

        let safe_end = self.pending.len() - hold_bytes;
        if safe_end == 0 {
            StopCheck::Continue(String::new())
        } else {
            let safe = self.pending[..safe_end].to_string();
            self.pending.drain(..safe_end);
            StopCheck::Continue(safe)
        }
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}
