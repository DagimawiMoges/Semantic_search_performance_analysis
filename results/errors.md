# Hata Analizi (250K Dilimi)

Karşılaştırılan sistemler: **BM25** vs **faiss-gemma-hnsw-768**

## 1. BM25'in ilk 10'da bulduğu, faiss-gemma-hnsw-768'in bulamadığı sorgular (2 adet)

### 1. `q0175` — where did city of brotherly love come from
- **Doğru sayfa başlığı:** Philadelphia
- **BM25 ilk 3:** List of Drake & Josh characters | Ek Hazaaron Mein Meri Behna Hai | List of performances on Top of the Pops
- **faiss-gemma-hnsw-768 ilk 3:** City of New Orleans (song) | He Ain't Heavy, He's My Brother | Blood is thicker than water

### 2. `q0230` — who is allowed to be apart of the european union
- **Doğru sayfa başlığı:** Holy See–European Union relations
- **BM25 ilk 3:** Member state of the European Union | European Union | Turn on red
- **faiss-gemma-hnsw-768 ilk 3:** European Union | Member state of the European Union | Enlargement of the European Union

## 2. faiss-gemma-hnsw-768'in ilk 10'da bulduğu, BM25'in bulamadığı sorgular (10 adet)

### 1. `q0050` — who won the ncaa women's championship last year 2017
- **Doğru sayfa başlığı:** 2017 NCAA Division I Women's Basketball Tournament
- **BM25 ilk 3:** NCAA Division I Women's Basketball Tournament | Big Ten Conference | UCLA–USC rivalry
- **faiss-gemma-hnsw-768 ilk 3:** 2017 NCAA Division I Women's Basketball Tournament | 2017 NCAA Division I Men's Basketball Tournament | NCAA Division I Women's Basketball Tournament

### 2. `q0057` — who wrote the song what child is this
- **Doğru sayfa başlığı:** What Child Is This?
- **BM25 ilk 3:** A Child's Garden of Verses | Mary's Boy Child | Piece by Piece (song)
- **faiss-gemma-hnsw-768 ilk 3:** What Child Is This? | God Bless the Child (Billie Holiday song) | Mary's Boy Child

### 3. `q0064` — what is a 10 80 in snow boarding
- **Doğru sayfa başlığı:** List of snowboard tricks
- **BM25 ilk 3:** Snow in Florida | Dyatlov Pass incident | History of the New York City Subway
- **faiss-gemma-hnsw-768 ilk 3:** 900 (skateboarding) | Shoe size | Shaun White

### 4. `q0078` — when was catch me if you can made
- **Doğru sayfa başlığı:** Catch Me If You Can
- **BM25 ilk 3:** Catch-22 (logic) | Catch-22 | Deadliest Catch
- **faiss-gemma-hnsw-768 ilk 3:** Catch Me If You Can | Catch-22 | Robin and the 7 Hoods

### 5. `q0093` — who sang first line of we are the world
- **Doğru sayfa başlığı:** We Are the World
- **BM25 ilk 3:** I Will Always Love You | Jai Ho (song) | Saudi Arabia
- **faiss-gemma-hnsw-768 ilk 3:** We Are the World | Do They Know It's Christmas? | Who Are You (song)

### 6. `q0095` — who sings i don't want to be lonely
- **Doğru sayfa başlığı:** Just Don't Want to Be Lonely
- **BM25 ilk 3:** How Do You Solve a Problem like Maria? | Traveling Wilburys | Rumours (Glee)
- **faiss-gemma-hnsw-768 ilk 3:** Just Don't Want to Be Lonely | I Wanna Be the Only One | I Don't Want to Live Without You

### 7. `q0097` — who were the major countries involved in the cold war
- **Doğru sayfa başlığı:** Cold War
- **BM25 ilk 3:** Cold war (general term) | List of proxy wars | Latin America–United States relations
- **faiss-gemma-hnsw-768 ilk 3:** Cold War | Cold war (general term) | Western Bloc

### 8. `q0099` — what are the main sources of economic growth in the us currently
- **Doğru sayfa başlığı:** Economy of the United States
- **BM25 ilk 3:** Economic liberalisation in India | Economy of Japan | Rostow's stages of growth
- **faiss-gemma-hnsw-768 ilk 3:** United States | Economy of the United States | Economic history of the United States

### 9. `q0109` — who's playing in the world series and when is it
- **Doğru sayfa başlığı:** 2017 World Series
- **BM25 ilk 3:** 2002 World Series | List of World Series champions | World Series
- **faiss-gemma-hnsw-768 ilk 3:** 2017 World Series | World Series | 2015 World Series

### 10. `q0112` — where do they drop in game of games
- **Doğru sayfa başlığı:** Ellen's Game of Games
- **BM25 ilk 3:** Are You Smarter than a 5th Grader? (U.S. game show) | 2022 Commonwealth Games | The Price Is Right (U.S. game show)
- **faiss-gemma-hnsw-768 ilk 3:** Ellen's Game of Games | Drop kick | List of Celebrity Juice games
