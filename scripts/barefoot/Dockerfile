FROM maven:3.9-eclipse-temurin-8

WORKDIR /app

COPY models/ProbETA/Model/MapMatching/pom.xml /app/pom.xml
COPY models/ProbETA/Model/MapMatching/barefoot-style.xml /app/barefoot-style.xml
COPY models/ProbETA/Model/MapMatching/src /app/src
COPY models/ProbETA/Model/MapMatching/map/tools/road-types.json /app/road-types.json

COPY scripts/barefoot/logback.xml /app/src/main/resources/logback.xml
COPY scripts/barefoot/BuildBfmap.java /app/src/main/java/com/bmwcarit/barefoot/cli/BuildBfmap.java
COPY scripts/barefoot/BatchMatch.java /app/src/main/java/com/bmwcarit/barefoot/cli/BatchMatch.java

RUN mvn -q package -DskipTests -Dformatter.skip=true && \
    cp /app/target/barefoot-0.1.5-matcher-jar-with-dependencies.jar /app/barefoot-matcher.jar
