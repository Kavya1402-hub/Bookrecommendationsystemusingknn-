from django.urls import path
from AdminApp import views

urlpatterns = [
    path('', views.RecommendBook, name='home'),
    path('RecommendBook', views.RecommendBook),
    path('RecommendAction', views.RecommendAction),
]
