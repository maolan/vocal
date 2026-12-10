#[derive(Debug, Clone)]
pub struct FeatureIndex {
    pub bank: Vec<Vec<f32>>,
}

impl FeatureIndex {
    pub fn empty() -> Self {
        Self { bank: Vec::new() }
    }
}
