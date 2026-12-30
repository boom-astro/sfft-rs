#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error("{0}")]
    Archive(String),
    #[error("an alert: {0}")]
    Alert(Box<apache_avro::Error>),
    #[error("Kafka: {0}")]
    Kafka(#[from] rdkafka::error::KafkaError),
    #[error("the store: {0}")]
    Store(#[from] rusqlite::Error),
    #[error("a file: {0}")]
    Io(#[from] std::io::Error),
    #[error("a JSON file: {0}")]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Image(#[from] phot::Error),
    #[error(transparent)]
    Subtraction(#[from] skydiff::Error),
}

impl From<apache_avro::Error> for Error {
    fn from(why: apache_avro::Error) -> Error {
        Error::Alert(Box::new(why))
    }
}
