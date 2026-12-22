plugins {
    java
    application
}

repositories {
    mavenCentral()
}

dependencies {
    implementation("org.opensearch.client:opensearch-java:2.20.0")
    implementation("org.apache.httpcomponents.client5:httpclient5:5.4.1")
    implementation("com.fasterxml.jackson.core:jackson-databind:2.18.2")
}

application {
    mainClass.set("quorix.Verify")
}
